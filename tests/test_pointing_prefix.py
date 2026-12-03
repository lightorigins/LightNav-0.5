"""parse_pointing_prefix: one reader for every pointing format a checkpoint may emit."""

from __future__ import annotations

import pytest

from lightnav.vln_utils import APOS_ROTL_ID, APOS_STOP_ID, APOS_WAIT_ID, parse_pointing_prefix

ACT = "<act_l0_1><act_l1_2>"


@pytest.mark.parametrize(
    ("text", "kwargs", "expected"),
    [
        (ACT, {}, (None, None, None, None)),
        (f"<apos_500><opos_0>{ACT}", {}, (500, 0, None, None)),
        (f"<apos_1299><opos_7>{ACT}", {}, (APOS_STOP_ID, 7, None, None)),
        (f"<apos_9999><opos_9999>{ACT}", {}, (None, None, None, None)),  # out of vocabulary
        (f"<apos><pos_10><pos_20><opos><pos_30><pos_40>{ACT}", {}, (None, None, (10, 20), (30, 40))),
        (f"<apos><rotl><opos><novis>{ACT}", {}, (None, None, None, None)),
        (f"<apos><pstop><opos><pos_30><pos_40>{ACT}", {}, (APOS_STOP_ID, None, None, (30, 40))),
        (f"<apos><pwait><opos><novis>{ACT}", {}, (APOS_WAIT_ID, None, None, None)),
        # no channel markers: apos slot, then opos slot
        (f"<pos_10><pos_20><pos_30><pos_40>{ACT}", {}, (None, None, (10, 20), (30, 40))),
        (f"<rotr><pos_30><pos_40>{ACT}", {}, (None, None, None, (30, 40))),
        # a coarse axis is reported on the 0..999 axis, at its cell centre
        (f"<apos><pos_1><pos_99><opos><novis>{ACT}", {"axis_bins": 100}, (None, None, (15, 995), None)),
        (f"[120,340],[none]{ACT}", {"pointing_format": "pairs"}, (None, None, (120, 340), None)),
        (f"[left],[5,6]{ACT}", {"pointing_format": "pairs"}, (APOS_ROTL_ID, None, None, (5, 6))),
    ],
)
def test_pointing_prefix(text, kwargs, expected):
    assert parse_pointing_prefix(text, **kwargs) == expected


def test_axis_bins_must_divide_the_stored_axis():
    with pytest.raises(ValueError, match="axis_bins"):
        parse_pointing_prefix(f"<apos><pos_1><pos_2>{ACT}", axis_bins=300)
