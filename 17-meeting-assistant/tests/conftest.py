import textwrap
from pathlib import Path

import pytest

NS = 'xmlns:nite="http://nite.sourceforge.net/"'


def _words(meeting, spk, items):
    rows = []
    for k, (s, e, txt, punc) in enumerate(items):
        p = ' punc="true"' if punc else ""
        st = f' starttime="{s}" endtime="{e}"' if s is not None else ""
        rows.append(f'<w nite:id="{meeting}.{spk}.words{k}"{st}{p}>{txt}</w>')
    rows.insert(1, '<vocalsound nite:id="x" starttime="0" endtime="0" type="laugh"/>')
    return f'<?xml version="1.0" encoding="ISO-8859-1"?>\n<nite:root {NS}>' + "".join(rows) + "</nite:root>"


@pytest.fixture
def manual(tmp_path: Path) -> Path:
    """Mini-corpus AMI au format NXT : réunion XX0001a, locuteurs A et B."""
    m = "XX0001a"
    (tmp_path / "words").mkdir()
    (tmp_path / "abstractive").mkdir()
    (tmp_path / "corpusResources").mkdir()
    (tmp_path / "words" / f"{m}.A.words.xml").write_text(_words(m, "A", [
        (0.0, 0.4, "Hello", False), (0.4, 0.4, ",", True), (0.5, 0.9, "everyone", False), (0.9, 0.9, ".", True),
        (1.0, 1.5, "Let's", False), (1.5, 2.0, "start", False), (6.0, 6.5, "Okay", False)]))
    (tmp_path / "words" / f"{m}.B.words.xml").write_text(_words(m, "B", [
        (0.6, 0.8, "Yeah", False), (3.0, 3.5, "The", False), (3.5, 4.0, "budget", False), (None, None, "is", False),
        (4.2, 4.6, "tight", False)]))
    (tmp_path / "abstractive" / f"{m}.abssumm.xml").write_text(textwrap.dedent(f"""\
        <?xml version="1.0" encoding="ISO-8859-1"?>
        <nite:root {NS}>
        <abstract nite:id="a"><sentence nite:id="s1">The group  met.</sentence> <sentence nite:id="s2">They talked budget.</sentence></abstract>
        <actions nite:id="b"><sentence nite:id="s3">B will check the budget.</sentence></actions>
        <decisions nite:id="c"><sentence nite:id="s4">NA.</sentence></decisions>
        <problems nite:id="d"><sentence nite:id="s5">The budget is tight.</sentence></problems>
        </nite:root>"""))
    (tmp_path / "corpusResources" / "meetings.xml").write_text(textwrap.dedent(f"""\
        <?xml version="1.0" encoding="ISO-8859-1"?>
        <nite:root {NS}><meeting nite:id="m1" observation="{m}">
        <speaker nite:id="s1" nxt_agent="A" global_name="FEE001" role="PM"/>
        <speaker nite:id="s2" nxt_agent="B" global_name="MEE002" role="ID"/>
        </meeting></nite:root>"""))
    return tmp_path
