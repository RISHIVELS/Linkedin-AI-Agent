from linkedin_agent import create_app
from linkedin_agent.app import APP_CSS, get_theme


def main() -> None:
    app = create_app()
    app.launch(theme=get_theme(), css=APP_CSS)


if __name__ == "__main__":
    main()
