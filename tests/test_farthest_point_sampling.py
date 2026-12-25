import pytest

torch = pytest.importorskip("torch")

from capx.serving.farthest_point_sampling import farthest_point_sample  # noqa: E402


def test_each_pick_is_the_point_farthest_from_those_before_it() -> None:
    xyz = torch.rand(2, 500, 3, generator=torch.Generator().manual_seed(0))
    picked = farthest_point_sample(xyz, 40)
    assert picked.shape == (2, 40) and picked.dtype == torch.long
    for cloud, indices in zip(xyz, picked, strict=True):
        for i in range(1, 40):
            nearest = ((cloud[:, None] - cloud[indices[:i]]) ** 2).sum(-1).min(dim=1).values
            assert indices[i] == nearest.argmax()


def test_the_first_point_follows_torch_s_seed() -> None:
    xyz = torch.rand(3, 100, 3)
    torch.manual_seed(7)
    first = farthest_point_sample(xyz, 5)
    torch.manual_seed(7)
    assert torch.equal(first, farthest_point_sample(xyz, 5))
