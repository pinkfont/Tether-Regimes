"""The 'answer key': approximate windows of well-known market stress.

The models never see this list. It is only used afterwards, to check whether
their 'stressed' label lines up with history. The windows are rough and the
list is incomplete (e.g. Oct 1989, early 2000 and Aug 2007 also had stress
spikes), so a model flagging stress outside these windows is not automatically
wrong.

One window is a CONTROL, not a crisis: 2022 was a big selloff in the US, but
the STI held up well (Singapore banks gained from higher interest rates). A
good model should NOT call it stressed, so it is excluded from the
"stressed on crisis days" score and reported separately.
"""

from __future__ import annotations

import pandas as pd

CRISES = [
    ("Gulf War", "1990-08-01", "1990-10-31"),
    ("Asian Financial Crisis", "1997-07-01", "1998-09-30"),
    ("Dot-com bust / 9-11", "2001-03-01", "2001-10-31"),
    ("SARS", "2003-03-01", "2003-05-31"),
    ("Global Financial Crisis", "2008-09-01", "2009-03-31"),
    ("Euro debt / US downgrade", "2011-08-01", "2011-10-31"),
    ("China devaluation", "2015-08-01", "2016-02-29"),
    ("COVID crash", "2020-02-20", "2020-04-30"),
    ("US rate-hike selloff", "2022-03-01", "2022-10-31"),
    ("Tariff shock", "2025-04-02", "2025-04-30"),
]


CONTROLS = {"US rate-hike selloff"}

# US answer key (S&P 500), used in Step 8. Here 2022 IS a crisis (a real US
# bear market), and the record-calm year 2017 is the control.
US_CRISES = [
    ("Asian crisis / Oct 1997 drop", "1997-10-20", "1997-11-14"),
    ("Russia / LTCM", "1998-08-01", "1998-10-15"),
    ("Dot-com bust / 9-11", "2001-03-01", "2001-10-31"),
    ("2002 bear-market bottom", "2002-07-01", "2002-10-31"),
    ("Global Financial Crisis", "2008-09-01", "2009-03-31"),
    ("Flash crash / Euro scare", "2010-05-01", "2010-07-15"),
    ("Euro debt / US downgrade", "2011-08-01", "2011-10-31"),
    ("China devaluation", "2015-08-15", "2016-02-29"),
    ("Q4 2018 selloff", "2018-10-01", "2018-12-31"),
    ("COVID crash", "2020-02-20", "2020-04-30"),
    ("2022 rate-hike bear market", "2022-01-15", "2022-10-31"),
    ("Tariff shock", "2025-04-02", "2025-04-30"),
    ("2017 record calm", "2017-01-01", "2017-12-31"),
]
US_CONTROLS = {"2017 record calm"}

ANSWER_KEYS = {"^STI": (CRISES, CONTROLS), "^GSPC": (US_CRISES, US_CONTROLS)}


def crisis_mask(index: pd.DatetimeIndex, include_controls: bool = False,
                market: str = "^STI") -> pd.Series:
    """True for dates inside the answer-key crisis windows (controls excluded)."""
    crises, controls = ANSWER_KEYS[market]
    mask = pd.Series(False, index=index)
    for name, start, end in crises:
        if name in controls and not include_controls:
            continue
        mask |= (index >= start) & (index <= end)
    return mask
