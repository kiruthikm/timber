"""SAM's mask decoder for hundreds of points on one photo, without the work it repeats for every point.

The decoder that comes with ultralytics copies the encoded photo once per point and draws each mask at full
size. Here what is the same for every point is worked out once, and a mask is drawn only round its point.
The answers there are the same up to rounding (see ``tests/test_sam_decoder.py``), in under half the time.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def _heads(x: torch.Tensor, count: int) -> torch.Tensor:
    batch, tokens, width = x.shape
    return x.view(batch, tokens, count, width // count).transpose(1, 2)


def _attend(layer: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    out = F.scaled_dot_product_attention(q, k, v)
    batch, heads, tokens, width = out.shape
    return layer.out_proj(out.transpose(1, 2).reshape(batch, tokens, heads * width))


def decode_near_points(
    decoder: Any,
    image: torch.Tensor,
    image_pe: torch.Tensor,
    sparse: torch.Tensor,
    dense: torch.Tensor,
    cells_xy: torch.Tensor,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(logits, scores, corners)`` of the three readings of each point.

    ``image`` and ``dense`` are (1, C, G, G): one photo and the no-mask prompt. ``cells_xy`` are the points in
    cells of that G x G grid, and ``window`` is the side, in cells, of the square drawn round each. ``corners``
    are the top left cells (x, y) of those squares, which are moved to lie inside the photo.
    """
    count, grid, transformer = sparse.shape[0], image.shape[-1], decoder.transformer
    own = torch.cat([decoder.iou_token.weight, decoder.mask_tokens.weight])[None].expand(count, -1, -1)
    query_pe = queries = torch.cat([own, sparse], dim=1)
    keys = (image + dense).flatten(2).transpose(1, 2)
    key_pe = image_pe.flatten(2).transpose(1, 2)

    for block in transformer.layers:
        if block.skip_first_layer_pe:
            queries = block.self_attn(q=queries, k=queries, v=queries)
        else:
            placed = queries + query_pe
            queries = queries + block.self_attn(q=placed, k=placed, v=queries)
        queries = block.norm1(queries)

        layer, placed_keys = block.cross_attn_token_to_image, keys + key_pe
        q = layer.q_proj(queries + query_pe)
        k, v = _heads(layer.k_proj(placed_keys), layer.num_heads), _heads(layer.v_proj(keys), layer.num_heads)
        if keys.shape[0] == 1:  # still the same photo for every point, so all of them ask it together
            seen = _attend(layer, _heads(q.reshape(1, -1, q.shape[-1]), layer.num_heads), k, v)
            seen = seen.view(count, -1, seen.shape[-1])
        else:
            seen = _attend(layer, _heads(q, layer.num_heads), k, v)
        queries = block.norm2(queries + seen)
        queries = block.norm3(queries + block.mlp(queries))

        layer = block.cross_attn_image_to_token
        q = _heads(layer.q_proj(placed_keys), layer.num_heads).expand(count, -1, -1, -1)
        k = _heads(layer.k_proj(queries + query_pe), layer.num_heads)
        keys = block.norm4(keys + _attend(layer, q, k, _heads(layer.v_proj(queries), layer.num_heads)))

    layer = transformer.final_attn_token_to_image
    seen = _attend(
        layer,
        _heads(layer.q_proj(queries + query_pe), layer.num_heads),
        _heads(layer.k_proj(keys + key_pe), layer.num_heads),
        _heads(layer.v_proj(keys), layer.num_heads),
    )
    queries = transformer.norm_final_attn(queries + seen)

    # Each step of the enlargement looks at one cell only, so a cut-out comes out as it does in the full mask.
    window = min(window, grid)
    corners = (cells_xy - 0.5 * window).round().long().clamp(0, grid - window)
    maps = keys.transpose(1, 2).reshape(count, -1, grid, grid)
    maps = torch.stack([
        one[:, y : y + window, x : x + window] for one, (x, y) in zip(maps, corners.tolist())
    ])
    drawn = decoder.output_upscaling(maps)
    # Reading 0 is SAM's single best guess; the three after it go from part to whole.
    readings = range(1, decoder.num_mask_tokens)
    weights = torch.stack([decoder.output_hypernetworks_mlps[i](queries[:, 1 + i]) for i in readings], dim=1)
    logits = (weights @ drawn.flatten(2)).view(count, len(readings), *drawn.shape[-2:])
    return logits, decoder.iou_prediction_head(queries[:, 0])[:, 1:], corners
