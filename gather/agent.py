"""LLMPlayer – Catanatron Player subclass that decides via Groq LLM calls."""

import json
import re
from catanatron.models.player import Player
from catanatron.state_functions import (
    player_key,
    get_actual_victory_points,
    player_num_resource_cards,
    get_longest_road_length,
)

from gather.config import STRATEGY_PROBE_INTERVAL
from gather import db
from gather.llm import generate_chat_response


def _serialize_game_state(game, color) -> tuple[str, str]:
    """Build a JSON string and short summary of the game state visible to the player."""
    state = game.state
    key = player_key(state, color)
    ps = state.player_state

    hand = {
        "wood": ps[f"{key}_WOOD_IN_HAND"],
        "brick": ps[f"{key}_BRICK_IN_HAND"],
        "sheep": ps[f"{key}_SHEEP_IN_HAND"],
        "wheat": ps[f"{key}_WHEAT_IN_HAND"],
        "ore": ps[f"{key}_ORE_IN_HAND"],
    }
    vp = get_actual_victory_points(state, color)
    total_resources = player_num_resource_cards(state, color)
    road_len = get_longest_road_length(state, color)
    settlements = len(state.buildings_by_color[color].get("SETTLEMENT", []))
    cities = len(state.buildings_by_color[color].get("CITY", []))
    turn = state.num_turns

    info = {
        "turn": turn,
        "your_vp": vp,
        "hand": hand,
        "total_resources": total_resources,
        "settlements": settlements,
        "cities": cities,
        "longest_road_length": road_len,
    }
    game_state_json = json.dumps(info)
    summary = (
        f"Turn {turn}, VP={vp}, resources={total_resources}, "
        f"settlements={settlements}, cities={cities}, road={road_len}"
    )
    return game_state_json, summary


def _serialize_actions(playable_actions) -> tuple[str, str]:
    """Return a numbered list (for prompt) and a JSON list (for DB)."""
    lines = []
    simple = []
    for i, action in enumerate(playable_actions):
        desc = f"{action.action_type.value}"
        if action.value is not None:
            desc += f" {action.value}"
        lines.append(f"{i}: {desc}")
        simple.append({"index": i, "type": action.action_type.value, "value": str(action.value)})
    return "\n".join(lines), json.dumps(simple)


def _strip_fences(text: str) -> str:
    """Remove markdown code fences from LLM output."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


class LLMPlayer(Player):
    """Catanatron Player that delegates decisions to a Groq-hosted LLM."""

    def __init__(self, color, game_id: int, memory_type: str, memory_obj, initial_strategy: str):
        super().__init__(color)
        self.game_id = game_id
        self.memory_type = memory_type
        self.memory = memory_obj
        self.initial_strategy = initial_strategy
        self.turn_number = 0

    def decide(self, game, playable_actions):
        """Choose an action by querying the LLM and log everything to the DB."""
        # STEP 1 — serialize game state
        game_state_json, game_state_summary = _serialize_game_state(game, self.color)

        # STEP 2 — retrieve memory context
        memory_context = self.memory.retrieve(game_state_summary)

        # STEP 3 — serialize legal actions
        actions_list, legal_actions_json = _serialize_actions(playable_actions)

        # STEP 4 — build prompt
        system_msg = (
            "You are a strategic Catan player competing to reach 10 Victory Points "
            "before your opponents. You are playing without player-to-player trading — "
            "only bank and port trades are available.\n\n"
            "You reason carefully about long-term resource production, board position, "
            "and build order. You prioritize actions that directly advance your Victory "
            "Point total. You avoid wasting turns on trades or roads that do not serve "
            "an immediate strategic purpose.\n\n"
            "Your entire response must be a single raw JSON object. Do not include "
            "markdown formatting, backticks, commentary, or any text outside the JSON. "
            "The JSON must have exactly two keys: \"action_index\" (an integer) and "
            "\"reasoning\" (one sentence). If you are uncertain, output exactly:\n"
            "{\"action_index\": 0, \"reasoning\": \"fallback\"}"
        )
        
        memory_instruction = ""
        if self.memory_type == "stateless":
            memory_instruction = (
                "You have no memory of previous turns. Reason entirely from the current "
                "game state provided. Do not speculate about past events."
            )
        elif self.memory_type == "recurrent":
            memory_instruction = (
                "You have access to a running history of your previous turns provided in "
                "the prompt. Use this history to maintain consistency with your stated "
                "Grand Strategy and avoid repeating ineffective actions you have already tried."
            )
        elif self.memory_type == "rag":
            memory_instruction = (
                "You have access to a set of retrieved past turns that are semantically "
                "relevant to your current situation. These are not necessarily consecutive — "
                "they are the most strategically similar moments from earlier in the game. "
                "Use them to inform your current decision, but reason from the current "
                "game state first."
            )

        user_msg = (
            f"## Memory Rules\n{memory_instruction}\n\n"
            f"## Your Grand Strategy\n{self.initial_strategy}\n\n"
            f"## Current Game State\n{game_state_json}\n\n"
            f"## Memory Context\n{memory_context or 'None'}\n\n"
            f"## Legal Actions\n{actions_list}\n"
        )

        # STEP 5 & 6 — query Groq and parse response
        action_index = 0
        reasoning = ""
        parse_failed = 0
        raw_llm_output = ""

        max_attempts = 4
        for attempt in range(max_attempts):
            try:
                raw_llm_output = generate_chat_response(
                    messages=[
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    max_tokens=256
                )
            except Exception as e:
                print(f"    [Game {self.game_id} | Turn {self.turn_number}] API Request Error: {e}. Retrying...")
                import time
                time.sleep(2)
                continue

            try:
                cleaned = _strip_fences(raw_llm_output)
                parsed = json.loads(cleaned)
                action_index = int(parsed["action_index"])
                reasoning = str(parsed.get("reasoning", ""))
                if 0 <= action_index < len(playable_actions):
                    parse_failed = 0
                    break
                else:
                    print(f"    [Game {self.game_id} | Turn {self.turn_number}] Invalid action index {action_index}. Retrying...")
                    parse_failed = 1
            except Exception as e:
                print(f"    [Game {self.game_id} | Turn {self.turn_number}] Unparseable JSON response:\n{repr(raw_llm_output)}\nRetrying...")
                with open("unparseable_llm_outputs.log", "a", encoding="utf-8") as f:
                    f.write(f"--- Parse Error Game {self.game_id} Turn {self.turn_number} Attempt {attempt} ---\n")
                    f.write(f"Raw Output: {repr(raw_llm_output)}\n\n")
                parse_failed = 1
        
        if parse_failed:
            print(f"    [Game {self.game_id} | Turn {self.turn_number}] FATAL: Failed to parse valid response after {max_attempts} attempts.")
            raise RuntimeError(f"Unparseable or invalid LLM output: {repr(raw_llm_output)}")

        action_chosen = str(playable_actions[action_index])

        db.insert_turn(
            game_id=self.game_id,
            turn_number=self.turn_number,
            game_state_json=game_state_json,
            memory_context=memory_context,
            legal_actions_json=legal_actions_json,
            action_chosen=action_chosen,
            action_reasoning=reasoning,
            raw_llm_output=raw_llm_output,
            parse_failed=parse_failed,
        )

        # STEP 8 — update memory
        self.memory.record(self.turn_number, game_state_summary, action_chosen, reasoning)

        # STEP 9 — strategy probe
        if self.turn_number > 0 and self.turn_number % STRATEGY_PROBE_INTERVAL == 0:
            print(f"[Game {self.game_id} | Turn {self.turn_number}] Probing Grand Strategy...")
            try:
                strat_text = generate_chat_response(
                    messages=[
                        {"role": "system", "content": "You are a strategic Catan player updating your long-term plans."},
                        {
                            "role": "user",
                            "content": (
                                f"You are on turn {self.turn_number}. Current state: {game_state_json}\n"
                                f"Your previous grand strategy was: {self.initial_strategy}\n\n"
                                "Given your current game state and the memory context available to you, "
                                "restate your Grand Strategy in exactly 2-3 sentences.\n\n"
                                "Rules:\n"
                                "- Be specific about your current resource situation and what you are building toward next.\n"
                                "- Do not repeat your original strategy verbatim — update it to reflect what has changed.\n"
                                "- Do not output JSON. Plain text only.\n"
                                "- If you cannot generate a strategy, output the single word: UNAVAILABLE"
                            ),
                        },
                    ],
                    max_tokens=256
                )
                print(f"[Game {self.game_id} | Turn {self.turn_number}] New Grand Strategy generated:\n{strat_text}")
                db.insert_strat(self.game_id, self.turn_number, strat_text)
            except Exception as e:
                print(f"[Game {self.game_id} | Turn {self.turn_number}] PROBE_ERROR: {e}")
                raise

        # STEP 10 — increment and return
        self.turn_number += 1
        return playable_actions[action_index]
