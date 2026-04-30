"""A test script to run one game for each memory architecture sequentially."""

from datetime import datetime, timezone

from catanatron.game import Game
from catanatron.models.player import Color
from catanatron.players.search import VictoryPointPlayer
from catanatron.state_functions import get_actual_victory_points

from gather.config import (
    MAX_TURNS,
)
from gather import db
from gather.agent import LLMPlayer
from gather.memory.stateless import StatelessMemory
from gather.memory.recurrent import RecurrentMemory
from gather.memory.rag import RAGMemory
from gather.llm import generate_chat_response


def get_initial_strategy(game_id: int, memory_type: str) -> str:
    """Ask Groq for an opening 3-5 sentence Grand Strategy."""
    try:
        content = generate_chat_response(
            messages=[
                {"role": "system", "content": "You are a strategic Catan player."},
                {
                    "role": "user",
                    "content": (
                        f"You are about to play a full game of Catan against two strong AlphaBeta "
                        f"opponents. Player-to-player trading is disabled — you may only trade with "
                        f"the bank or ports.\n\n"
                        f"Your memory architecture is: {memory_type}.\n\n"
                        "State your Grand Strategy in exactly 3-5 sentences. Cover:\n"
                        "1. Which resources you will prioritize producing\n"
                        "2. Your intended build order (roads, settlements, cities, dev cards)\n"
                        "3. Your primary win condition\n\n"
                        "Be specific and decisive. Do not hedge or list multiple options."
                    ),
                },
            ],
            max_tokens=300
        )
        return content or "No strategy generated."
    except Exception as e:
        print(f"Failed to get initial strategy: {e}")
        raise


def _make_memory(memory_type: str, game_id: int):
    """Instantiate the correct memory backend."""
    if memory_type == "stateless":
        return StatelessMemory()
    elif memory_type == "recurrent":
        return RecurrentMemory()
    elif memory_type == "rag":
        return RAGMemory(game_id)
    else:
        raise ValueError(f"Unknown memory type: {memory_type}")


def run_test():
    """Run RAG, recurrent, and stateless tests."""
    db.init_db()

    # We use high game IDs (991, 992, 993) to avoid colliding with the real 1-90 games.
    tests = [
        (991, "rag"),
        (992, "recurrent"),
        (993, "stateless"),
    ]

    for game_id, memory_type in tests:
        if db.is_game_completed(game_id):
            print(f"⏭ Test Game {game_id} ({memory_type}) already completed, skipping.")
            continue
        elif db.game_exists(game_id):
            print(f"⚠️ Test Game {game_id} ({memory_type}) partially completed. Deleting corrupt data to restart...")
            db.delete_game_data(game_id)

        print(f"\n==============================================")
        print(f"Starting Test: {memory_type.upper()} (Game ID {game_id})")
        print(f"==============================================")

        board_seed = game_id * 42

        db.insert_game(game_id, memory_type, board_seed)

        strategy = get_initial_strategy(game_id, memory_type)
        db.insert_strat(game_id, 0, strategy)

        memory_obj = _make_memory(memory_type, game_id)

        llm_player = LLMPlayer(
            color=Color.RED,
            game_id=game_id,
            memory_type=memory_type,
            memory_obj=memory_obj,
            initial_strategy=strategy,
        )

        bot_1 = VictoryPointPlayer(Color.BLUE)
        bot_2 = VictoryPointPlayer(Color.WHITE)
        catan_game = Game(
            players=[llm_player, bot_1, bot_2],
            seed=board_seed,
        )

        winning_color = None
        while catan_game.winning_color() is None and catan_game.state.num_turns < MAX_TURNS:
            current_player = catan_game.state.current_player()
            action = catan_game.play_tick()
            print(f"[{memory_type} | Turn {catan_game.state.num_turns}] "
                  f"{current_player.color.value} played {action.action_type.value} {action.value or ''}")

        winning_color = catan_game.winning_color()
        timed_out = 0
        total_turns = catan_game.state.num_turns
        
        if total_turns >= MAX_TURNS and winning_color is None:
            timed_out = 1
            print(f"[{memory_type} | Timeout at {MAX_TURNS} turns. Breaking tie...]")
            agent_vp = get_actual_victory_points(catan_game.state, Color.RED)
            bot_1_vp = get_actual_victory_points(catan_game.state, Color.BLUE)
            bot_2_vp = get_actual_victory_points(catan_game.state, Color.WHITE)
            
            max_vp = max(agent_vp, bot_1_vp, bot_2_vp)
            if agent_vp == max_vp:
                winning_color = Color.RED
            elif bot_1_vp == max_vp:
                winning_color = Color.BLUE
            else:
                winning_color = Color.WHITE

        ended_at = datetime.now(timezone.utc).isoformat()
        agent_vp = get_actual_victory_points(catan_game.state, Color.RED)

        if winning_color is None:
            winner = None
        elif winning_color == Color.RED:
            winner = "AGENT"
        elif winning_color == Color.BLUE:
            winner = "BOT_1"
        elif winning_color == Color.WHITE:
            winner = "BOT_2"
        else:
            winner = str(winning_color)

        db.update_game(game_id, winner, total_turns, agent_vp, ended_at, timed_out=timed_out)

        print(
            f"✓ TEST FINISHED | {memory_type} | Winner: {winner} | "
            f"Agent VP: {agent_vp} | Turns: {total_turns} | TimedOut: {timed_out}"
        )


if __name__ == "__main__":
    run_test()
