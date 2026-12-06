
from rich.console import Console
from rich.panel import Panel

from minipi.config import MODEL_NAME
from minipi.agent import Agent


console = Console()


def main():

    agent = Agent()

    console.print(
        Panel(
            f"[bold cyan]MiniPi v0.2[/bold cyan]\n"
            f"Local AI Coding Agent\n"
            f"Model: {MODEL_NAME}\n"
            f"Tools: list_files",
            title="Welcome",
            border_style="cyan"
        )
    )

    while True:

        try:
            user_input = console.input(
                "\n[bold green]You > [/bold green]"
            ).strip()

            if not user_input:
                continue

            if user_input == "/exit":
                console.print("[yellow]Goodbye![/yellow]")
                break

            if user_input == "/clear":
                agent.clear()
                console.print("[yellow]Conversation cleared.[/yellow]")
                continue

            console.print(
                "\n[bold cyan]MiniPi > [/bold cyan]",
                end=""
            )

            streamed_tokens = False

            def print_token(token: str):
                nonlocal streamed_tokens
                streamed_tokens = True
                console.print(token, end="", markup=False, highlight=False)
                console.file.flush()

            response = agent.run(user_input, on_token=print_token)

            if streamed_tokens:
                console.print()
            else:
                console.print(response, markup=False)

        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted.[/yellow]")
            break

        except Exception as error:
            console.print(
                f"\n[bold red]Error:[/bold red] {error}",
                markup=False
            )


if __name__ == "__main__":
    main()
