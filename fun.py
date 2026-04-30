"""
A fun one-off script where all 3 memory agents battle each other in one Catan game.
Does NOT store any data in data.db. Generates turn-by-turn graphics if possible,
and prints agent dialogue and reasoning continuously to stdout.
"""

import os
import time

# Essential Game Logic & State Managers
import gather.db as db
from catanatron.game import Game
from catanatron.models.player import Color

# The Three Distinct Memory Players
from gather.agent import LLMPlayer
from gather.memory.stateless import StatelessMemory
from gather.memory.recurrent import RecurrentMemory
from gather.memory.rag import RAGMemory
from data import get_initial_strategy

OUTPUT_DIR = "fun_turns"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# --- DB Monkey Patch ---
# Because we intercept the DB write inside `gather.agent`,
# we can prevent SQL touches entirely and hijack it to print dialogues directly.

def mock_insert_turn(game_id, turn_number, game_state_json, memory_context, legal_actions_json, action_chosen, action_reasoning, raw_llm_output, parse_failed):
    """Intercept logic printing dialogue and skipping SQLite writes."""
    print(f"\n💬 [Agent Thought Process & Dialogue]:\n{action_reasoning}")
    print(f"♟️ [Action Taken]: {action_chosen}\n")
    return 1

# Disable all persistent writes while preserving references used broadly by `gather/data.py`
db.insert_turn = mock_insert_turn
db.insert_strat = lambda *args, **kwargs: None
db.update_game = lambda *args, **kwargs: None
db.insert_game = lambda *args, **kwargs: None
db.is_game_completed = lambda *args, **kwargs: False
db.game_exists = lambda *args, **kwargs: False
db.init_db = lambda *args, **kwargs: None


def render_turn_graphic(game, turn_num):
    """Attempt to render a visual representation of the board via Catanatron SVGs."""
    try:
        svg_content = None
        # Different Catanatron versions expose `to_svg` in a few different places:
        if hasattr(game.state.board, 'to_svg'):
            svg_content = game.state.board.to_svg()
        elif hasattr(game.state, 'to_svg'):
            svg_content = game.state.to_svg()
            
        if svg_content is None:
            try:
                import catanatron.render as r
                if hasattr(r, 'Render'):
                    svg_content = r.Render(game).to_svg()
            except ImportError:
                pass
                
        if svg_content:
            filepath = os.path.join(OUTPUT_DIR, f"turn_{turn_num:03d}.svg")
            with open(filepath, "w") as f:
                f.write(svg_content)
    except Exception as e:
        # Catanatron might lack a native renderer on certain build states; skip quietly.
        pass


def main():
    print("=" * 70)
    print("     WELCOME TO THE ULTIMATE CATAN LLM AGENT SHOWDOWN!     ")
    print("=" * 70)
    print("Staging the components without hitting local databases...")
    
    game_id = 9999
    
    # 1. Initialize Memories
    print("Loading Memory Architectures...")
    mem_rag = RAGMemory(game_id)
    mem_recurrent = RecurrentMemory()
    mem_stateless = StatelessMemory()
    
    # 2. Extract Opening Declarations (Grand Strategies)
    print("\nConsulting the agents for their Opening Grand Strategies...\n(This queries the Groq API and might take a moment)\n")
    
    strat_rag = get_initial_strategy(game_id, "rag")
    print(f"[RAG Agent (RED)]:\n{strat_rag}\n")
    
    strat_recurrent = get_initial_strategy(game_id, "recurrent")
    print(f"[Recurrent Agent (BLUE)]:\n{strat_recurrent}\n")
    
    strat_stateless = get_initial_strategy(game_id, "stateless")
    print(f"[Stateless Agent (WHITE)]:\n{strat_stateless}\n")
    
    # 3. Create LLM Player Models corresponding to memory variants
    p_rag = LLMPlayer(Color.RED, game_id, "rag", mem_rag, strat_rag)
    p_recurrent = LLMPlayer(Color.BLUE, game_id, "recurrent", mem_recurrent, strat_recurrent)
    p_stateless = LLMPlayer(Color.WHITE, game_id, "stateless", mem_stateless, strat_stateless)
    
    # 4. Engine Boot Sequence
    print("\n" + "=" * 70)
    print("                       THE GAME BEGINS                        ")
    print("=" * 70)
    time.sleep(1)
    
    game = Game(players=[p_rag, p_recurrent, p_stateless])
    
    # Base Snapshot (Turn 0 essentially)
    render_turn_graphic(game, game.state.num_turns)
    
    # Engine Loop - limit to 150 turns safely
    while game.winning_color() is None and game.state.num_turns < 150:
        current_player = game.state.current_player()
        
        # Derive textual designation
        agent_type = "Unknown"
        if current_player.color == Color.RED:
            agent_type = "RAG Agent (RED)"
        elif current_player.color == Color.BLUE:
            agent_type = "Recurrent Agent (BLUE)"
        elif current_player.color == Color.WHITE:
            agent_type = "Stateless Agent (WHITE)"
            
        print(f"\n{'-'*70}\n♦ Turn {game.state.num_turns:03d} — {agent_type} is at the wheel...\n{'-'*70}")
        
        # Triggers internal DB call matching our monkey-patch, thus echoing logic logs to console instead of sql.
        action = game.play_tick()
        
        # Save snapshot graphic!
        render_turn_graphic(game, game.state.num_turns)
    
    # Game Over Tally
    print("\n" + "=" * 70)
    winning_color = game.winning_color()
    
    if winning_color == Color.RED:
        print("VICTORY FOR THE RAG MEMORY AGENT (RED)! 🏆")
    elif winning_color == Color.BLUE:
        print("VICTORY FOR THE RECURRENT MEMORY AGENT (BLUE)! 🏆")
    elif winning_color == Color.WHITE:
        print("VICTORY FOR THE STATELESS MEMORY AGENT (WHITE)! 🏆")
    else:
        print("THE MATCH ENDED IN A TIE / TIMEOUT ⏱️")
    print("=" * 70)
    print(f"\nAll generated turn SVGs have been dropped sequentially in `./{OUTPUT_DIR}`")

if __name__ == "__main__":
    main()
