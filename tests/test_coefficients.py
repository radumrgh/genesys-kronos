import pytest
from dataclasses import FrozenInstanceError
from village_sim.simulation.coefficients import COEFFICIENTS, HTNCoefficients

def test_coefficients_immutability():
    """Verify that coefficients are frozen and cannot be changed at runtime."""
    htn_coefs = COEFFICIENTS["htn"]
    assert isinstance(htn_coefs, HTNCoefficients)
    
    with pytest.raises(FrozenInstanceError):
        htn_coefs.CRITICAL_HUNGER_THRESHOLD = 0.99  # Should block mutation

def test_coefficients_structure():
    """Verify all global groups of coefficients are initialized."""
    assert "htn" in COEFFICIENTS
    assert "survival" in COEFFICIENTS
    assert "social" in COEFFICIENTS
    assert "cognitive" in COEFFICIENTS
    assert "agent" in COEFFICIENTS
    assert "move" in COEFFICIENTS
    assert "emotional" in COEFFICIENTS

def test_critical_thresholds_logic():
    """Verify critical mathematical constants don't break logic bounds."""
    htn_coefs = COEFFICIENTS["htn"]
    survival_coefs = COEFFICIENTS["survival"]
    
    assert 0.0 < htn_coefs.CRITICAL_HUNGER_THRESHOLD < 1.0, "Hunger threshold must be a percentage"
    assert survival_coefs.EAT_BASE_SCORE > 0.0, "Eat base score must be positive"
