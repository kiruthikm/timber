from __future__ import annotations

import pytest
import torch
from ultralytics.models.sam.modules.decoders import MaskDecoder
from ultralytics.models.sam.modules.transformer import TwoWayTransformer

from src.sam_decoder import decode_near_points


@pytest.mark.parametrize("window", [6, 16])
def test_it_answers_as_the_decoder_of_ultralytics_does(window: int) -> None:
    torch.manual_seed(3)
    decoder = MaskDecoder(
        transformer=TwoWayTransformer(depth=2, embedding_dim=32, num_heads=4, mlp_dim=64), transformer_dim=32
    ).eval()
    image, image_pe, dense = (torch.randn(1, 32, 16, 16) for _ in range(3))
    sparse = torch.randn(5, 2, 32)
    cells = torch.tensor([[0.2, 0.4], [8.0, 8.0], [15.9, 3.0], [5.5, 15.5], [11.0, 9.0]])

    with torch.inference_mode():
        full, full_scores = decoder(
            image_embeddings=image, image_pe=image_pe, sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense.expand(5, -1, -1, -1), multimask_output=True,
        )
        near, scores, corners = decode_near_points(decoder, image, image_pe, sparse, dense, cells, window)

    assert near.shape == (5, 3, 4 * window, 4 * window)
    assert torch.allclose(scores, full_scores, atol=1e-4)
    for index, (x, y) in enumerate(corners.tolist()):
        cut = full[index, :, 4 * y : 4 * (y + window), 4 * x : 4 * (x + window)]
        assert torch.allclose(near[index], cut, atol=1e-4)
        if window < 16:
            assert x <= cells[index, 0] <= x + window and y <= cells[index, 1] <= y + window
