from __future__ import annotations

if __package__:
    from ._language_samples import run_language
else:
    from _language_samples import run_language


def main() -> int:
    return run_language("fi")


if __name__ == "__main__":
    raise SystemExit(main())
