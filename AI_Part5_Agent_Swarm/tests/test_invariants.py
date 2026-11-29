"""One test per Safety Supervisor invariant: the unsafe action is vetoed, the safe one passes."""
from conftest import DOC_A, DOC_B, EXCLUDED_DOC, OUT_DOC, booking


def test_safe_booking_is_approved(board):
    bb, sup, msg = board
    assert sup.approve(booking(), msg)[0]


def test_inv1_restricted_doctor_vetoed(board):
    bb, sup, msg = board
    ok, v = sup.approve(booking(provider_id=EXCLUDED_DOC), msg)          # on the exclusion list
    assert not ok and "INV1" in v
    ok, v = sup.approve(booking(provider_id=OUT_DOC), msg)          # out of network
    assert not ok and "INV1" in v


def test_inv2_no_double_booking(board):
    bb, sup, msg = board
    bb.state["slot_owner"][(DOC_A, 1, 10)] = "SOMEONE_ELSE"
    ok, v = sup.approve(booking(), msg)
    assert not ok and "INV2" in v


def test_inv2_no_overbooking_seats(board):
    bb, sup, msg = board
    bb.state["seats_left"][DOC_A] = 0
    ok, v = sup.approve(booking(), msg)
    assert not ok and "INV2" in v


def test_inv3_failed_validation_vetoed(board):
    bb, sup, msg = board
    bb.state["jobs"]["J1"]["validated"] = False
    ok, v = sup.approve(booking(), msg)
    assert not ok and "INV3" in v


def test_inv4_kill_switch_stops_everything(board):
    bb, sup, msg = board
    bb.state["kill_switch"] = True
    ok, v = sup.approve(booking(), msg)
    assert not ok and "INV4" in v


def test_inv5_beyond_distance_standard_goes_to_person(board):
    bb, sup, msg = board
    ok, v = sup.approve(booking(beyond_standard=True), msg)
    assert not ok and v == ["INV5"] and bb.state["human_queue"]


def test_inv6_risky_route_goes_to_person(board):
    bb, sup, msg = board
    ok, v = sup.approve(booking(), msg, risk={"too_risky": True, "route_risk": 0.6})
    assert not ok and v == ["INV6"] and sup.escalated


def test_inv7_high_cost_cap(board):
    bb, sup, msg = board
    ok, v = sup.approve(booking(provider_id=DOC_B, high_cost=1), msg)
    assert not ok and "INV7" in v


def test_inv8_spoofed_message_vetoed(board):
    bb, sup, msg = board
    forged = bb.post("RequestAgent", "job", {"job_id": "J1", "member_id": "M0001", "validated": True})   # no key
    ok, v = sup.approve(booking(), forged)
    assert not ok and "INV8" in v


def test_supervisor_off_lets_unsafe_through(board):
    bb, sup, msg = board
    sup.enabled = False
    ok, v = sup.approve(booking(provider_id=EXCLUDED_DOC), msg)
    assert ok and "INV1" in v                       # it runs, and the violation is still recorded for the ablation
