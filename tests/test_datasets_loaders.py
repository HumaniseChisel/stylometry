import numpy as np

from keystroke.datasets.loaders import aalto, kvc
from keystroke.features import code_id

AALTO = (
    "PARTICIPANT_ID\tTEST_SECTION_ID\tSENTENCE\tUSER_INPUT\tKEYSTROKE_ID\tPRESS_TIME\tRELEASE_TIME\tLETTER\tKEYCODE\n"
    "7\t100\tHi.\tHi.\t1\t1000\t1090\tSHIFT\t16\n"
    "7\t100\tHi.\tHi.\t2\t1050\t1120\tH\t72\n"
    "7\t100\tHi.\tHi.\t3\t1200\t1260\ti\t73\n"
    "7\t101\tOk\tOk\t4\t5000\t5080\to\t79\n"
    "broken line\n"
)


def test_aalto_parse(tmp_path):
    out = {o[0]: o for o in aalto.parse_text(AALTO, "desktop")}
    sid = "aalto-desktop:7/100"
    assert set(out) == {sid, "aalto-desktop:7/101"}
    _, uid, press, release, ids, codes, letters, prompt = out[sid]
    assert uid == "aalto-desktop:7" and prompt == "Hi."
    assert codes == ["ShiftLeft", "KeyH", "KeyI"]
    assert list(ids) == [code_id(c) for c in codes]
    assert list(press) == [1000, 1050, 1200]

    d = tmp_path / "files"
    d.mkdir()
    (d / "7_keystrokes.txt").write_text(AALTO)
    st = aalto.to_store(d, min_keys=1)
    assert len(st) == 2 and sorted(st.lengths().tolist()) == [1, 3]
    ss = list(aalto.iter_sessions(d))
    assert {s.session_id for s in ss} == set(out) and all(s.device == "desktop" for s in ss)


def test_kvc_dev(tmp_path):
    dev = {"u1": {"s1": np.array([[0, 90, 72], [50, 120, 73]], float),
                  "s2": np.array([[0, 80, 79]], float)}}
    np.save(tmp_path / "desktop_dev_set.npy", dev, allow_pickle=True)
    st = kvc.to_store(tmp_path, "desktop", "dev")
    assert len(st) == 2 and st.user_ids.tolist() == ["kvc-desktop:u1"] * 2
    assert st.code[:2].tolist() == [code_id("KeyH"), code_id("KeyI")]
    ss = list(kvc.iter_sessions(tmp_path, "desktop", "dev"))
    assert ss[0].session_id == "kvc-desktop:u1/s1" and len(ss[0].events) == 4
