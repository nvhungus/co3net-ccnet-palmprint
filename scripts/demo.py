"""Verification demo for the video.

Planned behaviour:
* pick an enrolment image and a probe image from the TEST split,
* show both (palm region blurred or pixelated before display/recording),
  the distance, the threshold chosen on the validation split and the
  decision (accept / reject),
* cover: one genuine pair, one impostor pair, one failure case.

Never record or publish non-public biometric data; frames go to
demo_outputs/ (git-ignored).

TODO(owner): implement.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
