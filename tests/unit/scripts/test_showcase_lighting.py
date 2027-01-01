from types import SimpleNamespace

import pytest

from scripts.showcase_frames.lighting import compare_impact, light_course


pytestmark = pytest.mark.unit


def test_neutral_key_preserves_energy_and_softens_shadows():
    sun = SimpleNamespace(type="SUN", energy=5.2, angle=0.014, color=(1, 0.94, 0.84))
    light_course(sun)
    assert sun.color == (1, 1, 1)
    assert sun.use_shadow
    assert 0.04 < sun.angle < 0.15
    assert sun.energy == 5.2


def test_wrong_light_rejected_before_mutation():
    lamp = SimpleNamespace(type="POINT")
    with pytest.raises(ValueError, match="SUN"):
        light_course(lamp)
    assert vars(lamp) == {"type": "POINT"}


def test_paired_render_alternates_order_and_restores_neutral():

    sun = SimpleNamespace(
        type="SUN", angle=0.014, color=(1, 0.94, 0.84), use_shadow=True
    )
    samples = []

    def render(label):
        samples.append((label, tuple(sun.color)))

    compare_impact(sun, render, pairs=2)
    assert [item[0] for item in samples] == [
        "warmup",
        "before-0",
        "after-0",
        "after-1",
        "before-1",
    ]
    assert samples[1][1] == samples[4][1] == (1, 0.94, 0.84)
    assert samples[2][1] == samples[3][1] == sun.color == (1, 1, 1)


def test_optix_only_and_missing_gpu_fails_closed():
    from scripts.showcase_frames.lighting import select_optix

    cpu = SimpleNamespace(type="CPU", use=True)
    gpu = SimpleNamespace(type="OPTIX", use=False)
    select_optix([cpu, gpu])
    assert gpu.use and not cpu.use
    with pytest.raises(RuntimeError, match="OPTIX"):
        select_optix([cpu])


@pytest.mark.parametrize("pairs", [0, 1, 3])
def test_invalid_benchmark_does_not_render(pairs):
    with pytest.raises(ValueError, match="even"):
        compare_impact(
            SimpleNamespace(), lambda _: pytest.fail("rendered"), pairs=pairs
        )
