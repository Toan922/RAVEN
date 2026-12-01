# Test plan cases

Automated versions of the system-level test cases in `docs/group8-Test-Plan.docx` (§2.2 to §2.10). Each test is named
after its case (`test_tc09_...`), runs the real subsystems end to end, and replaces only what a test machine can't
have: Discord (a client that records posts and can fail like an outage), the drone (the project's own simulated
ground station, `raven.sim.ground_station`, over real UDP) and, where a scripted result is needed, the model.

Cases that need files outside git skip themselves when those are missing (so they skip on CI):
`videos/hit-uav.mp4` (the 110 s test video), the `hit-uav/` dataset, and ffmpeg with libx264 for the live cases.
The full-length real-speed TC-43 runs only with `RAVEN_LONG_TESTS=1` (about 4 minutes).

| Case | Test | Notes |
| --- | --- | --- |
| TC-01 | `test_configure_search_session.py::test_tc01_*` | Discord test message from a stand-in client |
| TC-02 | `test_tc02_*` | A stream link that can't be opened is only found once the feed starts (TC-12) |
| TC-03 | `test_tc03_*` | |
| TC-04 | `test_tc04_*` | |
| TC-05 | `test_tc05_*` | The four boundary values, through `ConfigValidator` (the Settings spin box can't enter them) |
| TC-06 | `test_tc06_*` | Same |
| TC-07 | `test_tc07_*` | |
| TC-08 | `test_tc08_*` | Relaunches the console window |
| TC-09 | **not covered** | `ConfigValidator` doesn't check the cooldown; only the Settings spin box limits it to 0 to 600 |
| TC-10 | `test_ingest_ir_footage.py::test_tc10_*` | Live, at 1 and 2 fps |
| TC-11 | `test_tc11_*` | A file that can't be read; a stream without a picture (stand-in capture) |
| TC-12 | `test_tc12_*` | Live; waits out the real 10 s |
| TC-13 | `test_tc13_*` | Live; stops and restarts the simulated ground station |
| TC-14 | `test_tc14_*` | Live; pauses the telemetry |
| TC-15 | `test_classify_ir_frames.py::test_tc15_*` | Plus the trained model on labelled HIT-UAV test images (needs the dataset) |
| TC-16 | `test_tc16_*` | "Logged with their result": expected failure, see `docs/conflict.md` |
| TC-17 | `test_tc17_*` | Same |
| TC-18 | `test_tc18_*` | Checked in the Detection Log database |
| TC-19 | `test_tc19_*` | |
| TC-20 | `test_tc20_*` | |
| TC-21 | `test_tc21_*` | |
| TC-22 | `test_geotag_detection.py::test_tc22_*` | Position checked against an independent calculation |
| TC-23 | `test_tc23_*` | |
| TC-24 | `test_tc24_*` | |
| TC-25 | `test_post_discord_alert.py::test_tc25_*` | |
| TC-26 | `test_tc26_*` | |
| TC-27 | `test_tc27_*` | |
| TC-28 | `test_tc28_*` | |
| TC-29 | `test_tc29_*` | |
| TC-30 | `test_tc30_*` | |
| TC-31 | `test_tc31_*` | The second alert lists both people, see `docs/conflict.md` |
| TC-32 | `tests/alert_notification/test_duplicate_suppressor.py::test_tc32_*` | Unit level (`DuplicateSuppressor`), not end to end |
| TC-33 | **not covered** | Nothing tests replay, marking Reviewed, or the status surviving a restart |
| TC-34 | **not covered** | Nothing tests how map pins are drawn |
| TC-35 | partly: `tests/gui/test_roles.py::test_viewer_cannot_start_or_review` | The viewer's permissions are tested; a live alert appearing without a refresh isn't |
| TC-36 | partly: `tests/gui/test_account_management.py::test_picking_a_role_saves_it_and_the_next_sign_in_uses_it` | Changes a role and signs in with it; doesn't create a Reviewer account |
| TC-37 | **not covered** | Nothing tests the first-launch administrator screen |
| TC-38 | `test_non_functional.py::test_tc38_*` | Also `tests/gui/test_roles.py` |
| TC-39 | `test_tc39_*` | Also `tests/console/test_accounts.py` |
| TC-40 | `test_tc40_*` | |
| TC-41 | `test_tc41_*` | |
| TC-42 | `test_tc42_*` | Trained model on the 110 s test video (needs the video) |
| TC-43 | `test_tc43_*` | A slow stand-in model always; the trained model on the full video with `RAVEN_LONG_TESTS=1` |
| TC-44 | manual | A person who doesn't know RAVEN reads sample alerts |
| TC-45 | `test_tc45_*` (skipped) | The evaluation success criteria give no numeric targets yet |
| TC-46 | manual | Installing a release on the ground computer; RAVEN against the unchanged simulator is exercised by TC-10 |
