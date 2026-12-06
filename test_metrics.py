import pytest

from cycling_coach.metrics import (
    average_power,
    ctl_ramp_rate,
    intensity_factor,
    normalized_power,
    performance_management_chart,
    training_stress_score,
    tss_from_power_stream,
)


def test_one_hour_at_ftp_is_100_tss():
    assert training_stress_score(3600, np_watts=250, ftp=250) == pytest.approx(100)


def test_half_hour_at_ftp_is_50_tss():
    assert training_stress_score(1800, np_watts=250, ftp=250) == pytest.approx(50)


def test_tss_scales_with_intensity_squared():
    # Same duration at IF 0.5 should be 25% of the TSS of IF 1.0.
    easy = training_stress_score(3600, np_watts=125, ftp=250)
    assert easy == pytest.approx(25)


def test_constant_power_np_equals_power():
    assert normalized_power([200.0] * 600) == pytest.approx(200)


def test_variable_power_np_exceeds_average():
    # Alternating 5 min hard / 5 min easy has the same average as steady
    # riding but a higher NP, which is the whole point of the metric.
    stream = ([300.0] * 300 + [100.0] * 300) * 3
    assert average_power(stream) == pytest.approx(200)
    assert normalized_power(stream) > 200


def test_short_ride_falls_back_to_average():
    assert normalized_power([100.0, 200.0, 300.0]) == pytest.approx(200)


def test_empty_stream_is_zero():
    assert normalized_power([]) == 0.0


def test_tss_from_power_stream_one_hour_at_ftp():
    assert tss_from_power_stream([250.0] * 3600, ftp=250) == pytest.approx(100)


def test_intensity_factor_rejects_bad_ftp():
    with pytest.raises(ValueError):
        intensity_factor(200, 0)


def test_first_day_ewma_values():
    # One 100 TSS day from a cold start.
    day = performance_management_chart([100.0])[0]
    assert day.ctl == pytest.approx(100 / 42)
    assert day.atl == pytest.approx(100 / 7)
    assert day.tsb == pytest.approx(100 / 42 - 100 / 7)


def test_ctl_converges_to_constant_daily_tss():
    series = performance_management_chart([60.0] * 400)
    assert series[-1].ctl == pytest.approx(60, abs=0.01)
    assert series[-1].atl == pytest.approx(60, abs=0.01)
    assert series[-1].tsb == pytest.approx(0, abs=0.01)


def test_rest_week_drops_fatigue_faster_than_fitness():
    block = [80.0] * 42 + [0.0] * 7
    series = performance_management_chart(block)
    before, after = series[41], series[-1]
    assert after.atl < before.atl * 0.5   # fatigue falls quickly
    assert after.ctl > before.ctl * 0.8   # fitness barely moves
    assert after.tsb > before.tsb         # form improves


def test_ramp_rate():
    series = performance_management_chart([100.0] * 30)
    ramp = ctl_ramp_rate(series, days=7)
    assert ramp == pytest.approx(series[-1].ctl - series[-8].ctl)
    assert ramp > 0


def test_ramp_rate_needs_enough_history():
    series = performance_management_chart([100.0] * 3)
    with pytest.raises(ValueError):
        ctl_ramp_rate(series, days=7)