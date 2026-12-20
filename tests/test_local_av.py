# SPDX-License-Identifier: Apache-2.0
import subprocess

import pytest

from halolive import local_av

C922_CTRLS_SAMPLE = """
User Controls

                     brightness 0x00980900 (int)    : min=0 max=255 step=1 default=128 value=128 flags=has-min-max
                       contrast 0x00980901 (int)    : min=0 max=255 step=1 default=128 value=128 flags=has-min-max
                     saturation 0x00980902 (int)    : min=0 max=255 step=1 default=128 value=128 flags=has-min-max
        white_balance_automatic 0x0098090c (bool)   : default=1 value=1
                           gain 0x00980913 (int)    : min=0 max=255 step=1 default=0 value=0 flags=has-min-max
           power_line_frequency 0x00980918 (menu)   : min=0 max=2 default=2 value=2 (60 Hz)
\t\t\t\t0: Disabled
\t\t\t\t1: 50 Hz
\t\t\t\t2: 60 Hz
      white_balance_temperature 0x0098091a (int)    : min=2000 max=6500 step=1 default=4000 value=4000 flags=inactive, has-min-max
                      sharpness 0x0098091b (int)    : min=0 max=255 step=1 default=128 value=128 flags=has-min-max
         backlight_compensation 0x0098091c (int)    : min=0 max=1 step=1 default=0 value=0 flags=has-min-max

Camera Controls

                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=3 (Aperture Priority Mode)
\t\t\t\t1: Manual Mode
\t\t\t\t3: Aperture Priority Mode
         exposure_time_absolute 0x009a0902 (int)    : min=3 max=2047 step=1 default=250 value=250 flags=inactive, has-min-max
     exposure_dynamic_framerate 0x009a0903 (bool)   : default=0 value=0
                   pan_absolute 0x009a0908 (int)    : min=-36000 max=36000 step=3600 default=0 value=0 flags=has-min-max
                  tilt_absolute 0x009a0909 (int)    : min=-36000 max=36000 step=3600 default=0 value=0 flags=has-min-max
                 focus_absolute 0x009a090a (int)    : min=0 max=250 step=5 default=0 value=0 flags=inactive, has-min-max
     focus_automatic_continuous 0x009a090c (bool)   : default=1 value=1
                  zoom_absolute 0x009a090d (int)    : min=100 max=500 step=1 default=100 value=100 flags=has-min-max
"""


def test_parse_v4l2_ctrls_and_validation():
    ctrls = local_av.parse_v4l2_ctrls(C922_CTRLS_SAMPLE)
    assert len(ctrls) == 17
    by_name = {c["name"]: c for c in ctrls}
    assert by_name["brightness"]["group"] == "User Controls"
    assert by_name["brightness"]["max"] == 255 and by_name["brightness"]["inactive"] is False
    assert by_name["white_balance_temperature"]["inactive"] is True
    assert by_name["auto_exposure"]["group"] == "Camera Controls"
    assert [o["value"] for o in by_name["auto_exposure"]["menu_options"]] == [1, 3]
    assert [o["label"] for o in by_name["power_line_frequency"]["menu_options"]] == ["Disabled", "50 Hz", "60 Hz"]

    with pytest.raises(ValueError):
        local_av.validate_v4l2_device("/dev/video0; rm -rf /")
    with pytest.raises(ValueError):
        local_av.validate_alsa_device("plughw:0,0; id")
    with pytest.raises(ValueError):
        local_av.record_host_mic_wav("bad;device", 2.0)


def test_apply_and_reset_v4l2_controls_ordering_and_persistence(tmp_path, monkeypatch):
    ctrl_file = tmp_path / "camera_controls.json"
    monkeypatch.setenv("HALOLIVE_CAMERA_CONTROLS_PATH", str(ctrl_file))

    calls: list[list[str]] = []

    def _fake_run(cmd, **kw):
        calls.append(cmd)
        if "--list-ctrls-menus" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=C922_CTRLS_SAMPLE, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(local_av.subprocess, "run", _fake_run)

    res = local_av.apply_v4l2_controls(
        "/dev/video0",
        {"white_balance_temperature": 5200, "brightness": 999, "white_balance_automatic": False},
    )
    assert res["ok"] is True
    assert res["applied"]["brightness"] == 255
    assert res["applied"]["white_balance_automatic"] == 0
    assert res["applied"]["white_balance_temperature"] == 5200

    set_cmds = [c[-1] for c in calls if "-c" in c]
    assert set_cmds[0] == "white_balance_automatic=0"
    assert local_av.load_saved_camera_controls("/dev/video0")["brightness"] == 255

    rst = local_av.reset_v4l2_controls("/dev/video0")
    assert rst["ok"] is True
    assert local_av.load_saved_camera_controls("/dev/video0") == {}
