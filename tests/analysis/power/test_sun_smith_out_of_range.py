"""Sun and Smith (2015) outside its correlations' range (review finding 5).

The pulp mill's second stage (63.2 to 3.46 bar, 10.79 kg/s) has a slightly
wet back-pressure exit, which switched it to the condensing-turbine
coefficients. At a 3.46 bar exhaust those give -87,970 kW, which the
efficiency floor then silently replaced with a tenth of the isentropic work.
"""

import pytest

from OpenPinch.analysis.power.steam_turbine import _work_SunModel


def test_a_wet_back_pressure_exit_keeps_its_coefficients_when_the_condensing_ones_do_not_apply():
    work = _work_SunModel(63.203, 3189.3, 3.457, 2731.4, 10.789, 10.789, 625.30, 1.0)

    # The back-pressure coefficients' own prediction: efficiency 0.748.
    assert work == pytest.approx(5043.1, rel=1e-3)
