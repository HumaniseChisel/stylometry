import numpy as np

from ksd.keys import code_id
from ksd.loaders import aalto, kvc

AALTO = (
    "PARTICIPANT_ID\tTEST_SECTION_ID\tSENTENCE\tUSER_INPUT\tKEYSTROKE_ID\tPRESS_TIME\tRELEASE_TIME\tLETTER\tKEYCODE\n"
    "7\t100\tHi.\tHi.\t1\t1000\t1090\tSHIFT\t16\n"
    "7\t100\tHi.\tHi.\t2\t1050\t1120\tH\t72\n"
    "7\t100\tHi.\tHi.\t3\t1200\t1260\ti\t73\n"
    "7\t101\tOk\tOk\t4\t5000\t5080\to\t79\n"
    "broken line\n"
)


def test_aalto_parse(tmp_path):
    out = aalto.parse_text(AALTO, "desktop")
    out = {o[0]: o for o in out}
    sid = "aalto-desktop:7/100"
    assert set(out) == {sid, "aalto-desktop:7/101"}
    _, uid, press, release, ids, codes, letters = out[sid]
    assert uid == "aalto-desktop:7"
    assert codes == ["ShiftLeft", "KeyH", "KeyI"]
    assert ids.tolist() == [code_id(c) for c in codes]
    assert press.tolist() == [1000, 1050, 1200]

    d = tmp_path / "files"
    d.mkdir()
    (d / "7_keystrokes.txt").write_text(AALTO)
    st = aalto.to_store(d, min_keys=1)
    assert len(st) == 2 and st.lengths().tolist() in ([3, 1], [1, 3])


def test_kvc_dev(tmp_path):
    dev = {"u1": {"s1": np.array([[0, 90, 72], [50, 120, 73]], float),
                  "s2": np.array([[0, 80, 79]], float)}}
    np.save(tmp_path / "desktop_dev_set.npy", dev, allow_pickle=True)
    st = kvc.to_store(tmp_path, "desktop", "dev")
    assert len(st) == 2 and st.user_ids.tolist() == ["kvc-desktop:u1"] * 2
    assert st.code[:2].tolist() == [code_id("KeyH"), code_id("KeyI")]
    (tmp_path / "desktop_comparisons.txt").write_text("[('a', 'b'), ('a', 'c')]")
    assert kvc.read_comparisons(tmp_path, "desktop") == [("a", "b"), ("a", "c")]
