"""
EyeGuard entry point — ``python -m eyeguard``
"""

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="eyeguard",
        description="EyeGuard — Trigger an alarm when your eyes aren't focused on the screen.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without system tray UI (useful for testing or Wayland without tray support)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose debug logging",
    )

    args = parser.parse_args()

    from .app import EyeGuardApp

    app = EyeGuardApp(debug=args.debug, headless=args.headless)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
