"""
main.py
Run: python main.py
Then chat. Exit with /exit. Restart the script and ask about something you
told it earlier -> that's the cross-session recall in action (memory_db/ persists).

Handy commands while chatting:
  /stats            - show memory counts by type
  /memories         - list active memories (id prefix, type, importance, content)
  /remember <text>  - force-store a permanent memory (importance 1.0, never decays)
  /forget <id8>     - archive a specific memory by its 8-char id prefix (see /memories)
  /exit             - run a final forgetting pass and quit
"""
import os
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()
from agent import MemoryAgent  # noqa: E402  (import after load_dotenv on purpose)

console = Console()


def main():
    user_id = console.input("[bold cyan]user id[/] (same id = same memory next time): ").strip() or "demo_user"
    memory_dir = os.getenv("MEMORY_DB_DIR", "./memory_db")
    agent = MemoryAgent(user_id=user_id, memory_dir=memory_dir)

    console.print(Panel(
        f"MemoryAgent ready for [bold]{user_id}[/]. "
        f"Commands: /stats /memories /remember <text> /forget <id8> /exit",
        style="green",
    ))

    while True:
        user_msg = console.input("[bold]you>[/] ").strip()
        if not user_msg:
            continue

        if user_msg == "/exit":
            report = agent.memory.run_forgetting_pass()
            console.print(f"[dim]final forgetting pass: {report}[/dim]")
            break

        if user_msg == "/stats":
            console.print(agent.stats())
            continue

        if user_msg == "/memories":
            for m in agent.memory.list_active():
                console.print(
                    f"[dim]{m['id'][:8]}[/dim]  [{m['mem_type']:<10}] "
                    f"imp={m['importance']:.2f}  {m['content']}"
                )
            continue

        if user_msg.startswith("/remember "):
            content = user_msg[len("/remember "):].strip()
            if content:
                mem_id = agent.memory.pin(content, agent.session_id)
                console.print(f"[green]pinned memory {mem_id[:8]} (importance 1.0, won't decay)[/green]")
            continue

        if user_msg.startswith("/forget "):
            prefix = user_msg[len("/forget "):].strip()
            ok = agent.memory.forget_by_id_prefix(prefix)
            console.print("[green]archived.[/green]" if ok else "[red]no matching memory id.[/red]")
            continue

        result = agent.chat(user_msg)
        console.print(f"[bold magenta]agent>[/] {result['reply']}")
        if result["used_memories"]:
            console.print(f"[dim]  recalled: {result['used_memories']}[/dim]")
        if result["new_memories_written"]:
            console.print(f"[dim]  wrote {result['new_memories_written']} new memory(ies)[/dim]")
        if result["corrected_memories"]:
            console.print(f"[yellow]  updated {result['corrected_memories']} memory(ies) based on your correction[/yellow]")
        if result["forgetting_report"]:
            console.print(f"[dim]  forgetting pass: {result['forgetting_report']}[/dim]")


if __name__ == "__main__":
    main()