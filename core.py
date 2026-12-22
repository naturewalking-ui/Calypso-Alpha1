# core.py

import json
import logging
import os
import queue
import re
import sys
import subprocess
import threading
import urllib.request
import urllib.error
import torch
import time
import random
import glob
import ctypes
import shutil
from datetime import datetime
from pathlib import Path
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# System Engine Imports
from modules.config import config
from modules.gpu_lock import gpu_vram_lock
from modules.gui import GUIEngine
from modules.audio import AudioEngine
from modules.avatar_system import AvatarModule
from modules.scenario_engine import ScenarioEngine
from modules.coding_processor import CodingModule
from modules.image_generator import ImageGenerator
from modules.music_processor import CalypsoMusicProcessor
from modules.music_manager import MusicEngine
from modules.media_processor import MediaProcessor
from modules.document_processor import DocumentModule
from modules.email_service import EmailService
from modules.autonomous_agency import AutonomousAgencyEngine, AgencyContext, CheckEmailTask, call_ollama
from modules.alarm_service import AlarmService
from modules.library_engine import LibraryEngine
from modules.settings_manager import settings_manager
from modules.prompt_builder import build_system_prompt
from modules.onboarding_dialog import OnboardingWindow
from modules.web_research_engine import WebResearchEngine
from modules.debugger import DiagnosticEngine, DiagnosticHUD
from modules.conclave import ConclaveEngine
from modules.deep_mind import DeepMindEngine
from modules.deep_mind_agent import DeepMindAgent
from modules.goal_manager import GoalManager
from modules.budget_manager import BudgetManager
from modules.nutrition_manager import NutritionManager
from modules.tokenizer_window import tokenizer_engine
# Emotion Subsystem Imports
from modules.emotion.vader import VaderEngine
from modules.emotion.neurochemistry import NeuroChemistryEngine
from modules.emotion.esteem import EsteemEngine
from modules.emotion.homeostasis import HomeostaticGravityEngine
from modules.emotion.affinity import AffinityEngine
from modules.emotion.personas import PersonaEngine
from modules.emotion.memory import MemoryEngine
from modules.emotion.deception import DeceptionEngine
from modules.emotion.subconscious import SubconsciousEngine
from modules.emotion.hippocampus import HippocampusEngine
from modules.emotion.knowledgegraph import KnowledgeGraphEngine
from modules.emotion.relational_resonance import RelationalResonanceEngine
from modules.emotion.ambiguity import analyze_ambiguity_local
from modules.emotion.associative_curiosity import AssociativeCuriosityEngine
from modules.emotion.temporal import TemporalEngine
from modules.emotion.macro_reverie import MacroReverieEngine
from modules.emotion.life_quests import LifeQuestEngine

# External Models

def preload_cuda_libs():
    """
    Automatically discovers and preloads CUDA 12 runtime libraries 
    (from nvidia-*-cu12 pip packages) across both Linux and Windows.
    """
    is_windows = sys.platform == "win32"

    for site_dir in sys.path:
        nvidia_path = os.path.join(site_dir, "nvidia")
        if not os.path.isdir(nvidia_path):
            continue

        if is_windows:
            # On Windows, pip puts DLLs inside 'bin' folders
            for sub in ["cublas", "cudnn"]:
                bin_dir = os.path.join(nvidia_path, sub, "bin")
                if os.path.isdir(bin_dir):
                    # Python 3.8+ Windows standard for loading native extensions
                    try:
                        os.add_dll_directory(bin_dir)
                    except Exception:
                        pass
                    # Preload any matching DLLs
                    for dll in glob.glob(os.path.join(bin_dir, "*.dll")):
                        try:
                            ctypes.CDLL(dll)
                        except Exception:
                            pass
        else:
            # On Linux, shared objects reside in 'lib' folders
            for pattern in ["cublas/lib/libcublas*.so*", "cudnn/lib/libcudnn*.so*"]:
                for lib in glob.glob(os.path.join(nvidia_path, pattern)):
                    try:
                        ctypes.CDLL(lib)
                    except Exception:
                        pass

preload_cuda_libs()
from faster_whisper import WhisperModel
from kokoro import KPipeline

print("======== Booting Emotion Core ========\n")

def open_folder(path):
    path_str = str(path)
    if not os.path.exists(path_str):
        os.makedirs(path_str, exist_ok=True)

    if sys.platform == "win32":
        os.startfile(path_str)
    elif sys.platform == "darwin":
        subprocess.run(["open", path_str])
    else:
        clean_env = os.environ.copy()
        for var in ["PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"]:
            clean_env.pop(var, None)

        subprocess.Popen(
            ["xdg-open", path_str],
            env=clean_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True
        )


def shutdown_app(root_window=None):
    print("Shutting down Emotion Core...")
    if root_window:
        try:
            root_window.destroy()
        except Exception:
            pass
    sys.exit(0)


def setup_logging():
    logger = logging.getLogger("EmotionEngine")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        file_handler = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
        file_handler.setFormatter(formatter)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)
    return logger


logger = logging.getLogger("EmotionEngine")


_OTHER_PROTOCOL_TAG_RE = (
    r'\[(?:NEW_MILESTONE|IMAGE_STYLE_NOTE|REMEMBER_DATE|SET_GOAL|GOAL_PROGRESS|LOG_EXPENSE|SET_BUDGET|SET_BILL_DUE|SAVE_RECIPE|ALDI_ITEM|PLAN_MEAL|ENTER_SCENARIO|EXIT_SCENARIO|GOAL_ACHIEVED|SCENARIO_COMPLETE|'
    r'CODE_PROMPT|EVOLVE_TRAIT|SCENARIO_PROMPT|CREATE_SCENARIO|SET_ALARM|'
    r'OFFER_MIND_KEY|SANCTUARY_KEY|MUSIC_PROMPT|MUSIC)(?::|\])'
)


def _extract_and_strip_image_prompts(text: str) -> tuple[str, str | None]:
    """
    Extracts [IMAGE_PROMPT: ...] from text while handling nested square brackets
    (e.g. [IMAGE_PROMPT: Calypso [action], [setting]]) or split bracket groups
    (e.g. [IMAGE_PROMPT: Calypso], [setting]), and strips the entire tag span.
    """
    extracted_prompt = None
    tag_open_re = re.compile(r'\[IMAGE_PROMPT:\s*', flags=re.IGNORECASE)

    while True:
        m = tag_open_re.search(text)
        if not m:
            break

        start = m.start()
        i = m.end()
        n = len(text)
        depth = 1

        while i < n:
            # Stop if another distinct protocol tag begins
            if text[i] == '[' and re.match(_OTHER_PROTOCOL_TAG_RE, text[i:], flags=re.IGNORECASE):
                break
            if text[i] == '[':
                depth += 1
            elif text[i] == ']':
                depth -= 1
                if depth == 0:
                    i += 1
                    # Consume any adjacent extra closing brackets ']]'
                    while i < n and text[i] == ']':
                        i += 1
                    # Check if the model immediately continued with ', [setting details]]'
                    cont_match = re.match(r'^\s*,\s*\[', text[i:])
                    if cont_match and not re.match(
                        r'^\s*,\s*' + _OTHER_PROTOCOL_TAG_RE, text[i:], flags=re.IGNORECASE
                    ):
                        i += cont_match.end()
                        depth = 1
                        continue
                    break
            i += 1

        raw_inner = text[m.end():i].strip()
        # Strip trailing closing bracket(s) and any nested placeholder brackets
        raw_inner = re.sub(r'\]+\s*$', '', raw_inner).strip()
        cleaned_inner = re.sub(r'[\[\]<>]', '', raw_inner)
        cleaned_inner = re.sub(r'\s*,\s*,\s*', ', ', cleaned_inner)
        cleaned_inner = re.sub(r'\s+', ' ', cleaned_inner).strip(' ,')

        if cleaned_inner:
            extracted_prompt = cleaned_inner

        text = text[:start] + text[i:]

    # Also strip any orphan trailing ', [scene description]]' artifact left at the end of a turn
    text = re.sub(r'(?:\n|\s)*,\s*\[[^\[\]\n]{10,}\]\]+\s*$', '', text)
    return text, extracted_prompt


# Match complete or truncated trailing repetition loops (e.g. "word word word..." or phrase loops)
_REPETITION_LOOP_RE = re.compile(
    r'(\b\w[\w\s,\'\-]{0,40}?\b)(?:[\s,]+(?:\1\b)){3,}(?:[\s,]+[\w\'\-]*)?$',
    flags=re.IGNORECASE
)
_CHAR_STUTTER_RE = re.compile(r'(\b\w[\w\s,\'\-]{1,30}?)(?:\s*\1){5,}.{0,30}$', flags=re.DOTALL)


def _detect_and_strip_repetition(text: str) -> tuple[bool, str]:
    """
    Detects degenerate LLM token repetition loops (word/phrase stutters or character loops)
    at the tail of the stream and returns (is_looping, cleaned_text_keeping_first_occurrence).
    """
    if not text or len(text) < 25:
        return False, text

    m = _REPETITION_LOOP_RE.search(text)
    if m:
        cleaned = text[:m.start()] + m.group(1)
        return True, cleaned.rstrip()

    m_char = _CHAR_STUTTER_RE.search(text)
    if m_char:
        unit = m_char.group(1)
        if unit.strip():
            cleaned = text[:m_char.start()] + unit
            return True, cleaned.rstrip()

    # Check N-gram word tail repetition (1 to 10 words repeated >= 4 times consecutively)
    tail_slice = text[-600:]
    words = tail_slice.split()
    n_words = len(words)
    for k in range(1, 11):
        reps = 4 if k >= 2 else 5
        if n_words >= k * reps:
            pattern = [w.lower().strip(".,!?;:\"'()") for w in words[-k:]]
            if not any(pattern):
                continue
            match_count = 1
            for r in range(2, reps + 4):
                if n_words < k * r:
                    break
                segment = [w.lower().strip(".,!?;:\"'()") for w in words[-k * r : -k * (r - 1)]]
                if segment == pattern:
                    match_count += 1
                else:
                    break
            if match_count >= reps:
                # Strip the repeated tail occurrences from the text while keeping the first occurrence
                phrase_pattern = r'(?:\s+' + r'\s+'.join(re.escape(w) for w in words[-k:]) + r'){' + str(match_count - 1) + r',}\s*$'
                cleaned = re.sub(phrase_pattern, '', text, flags=re.IGNORECASE)
                return True, cleaned.rstrip()

    return False, text


def extract_and_clean(text: str, is_email_mode: bool = False):
    clean_text = text

    # 1. Strip complete <think>...</think> blocks (case-insensitive)
    clean_text = re.sub(r'<think>.*?</think>', '', clean_text, flags=re.DOTALL | re.IGNORECASE)

    # 2. Resilient check: If unclosed <think> exists, salvage thought rather than causing amnesia blank
    if re.search(r'<think>', clean_text, flags=re.IGNORECASE):
        after_strip = re.sub(r'<think>.*$', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
        if after_strip.strip():
            clean_text = after_strip
        else:
            thought_val = re.sub(r'</?think>', '', clean_text, flags=re.IGNORECASE).strip()
            _, thought_val = _detect_and_strip_repetition(thought_val)
            clean_text = f"*(speaking aloud from her deep deliberations)* \"{thought_val}\"" if thought_val else ""

    # 3. Strip any rogue orphan </think> tags
    clean_text = re.sub(r'^.*?</think>', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'</?think>', '', clean_text, flags=re.IGNORECASE)

    # 3.5 Strip any degenerate trailing repetition loops before and after protocol extraction
    _, clean_text = _detect_and_strip_repetition(clean_text)

    # Extract Action and Syntax Protocols from clean_text (never from inside <think> blocks)
    clean_text, image_prompt = _extract_and_strip_image_prompts(clean_text)

    milestone_match = re.search(r'\[NEW_MILESTONE:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    new_milestone = milestone_match.group(1).strip() if milestone_match else None

    scenario_match = re.search(r'\[ENTER_SCENARIO:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    entered_scenario_id = scenario_match.group(1).strip() if scenario_match else None

    code_match = re.search(r'\[CODE_PROMPT:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    code_prompt = code_match.group(1).strip() if code_match else None

    evolve_match = re.search(r'\[EVOLVE_TRAIT:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    evolve_trait_val = evolve_match.group(1).strip() if evolve_match else None

    sc_synth_match = re.search(r'\[(?:SCENARIO_PROMPT|CREATE_SCENARIO):\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    scenario_prompt = sc_synth_match.group(1).strip() if sc_synth_match else None

    alarm_match = re.search(r'\[SET_ALARM:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    set_alarm_val = alarm_match.group(1).strip() if alarm_match else None

    mind_key_match = re.search(r'\[(?:OFFER_MIND_KEY|SANCTUARY_KEY):\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    mind_key = mind_key_match.group(1).strip() if mind_key_match else None

    music_match = re.search(r'\[(?:MUSIC_PROMPT|MUSIC):\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    music_prompt = music_match.group(1).strip() if music_match else None

    remember_date_match = re.search(r'\[REMEMBER_DATE:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    remember_date_val = remember_date_match.group(1).strip() if remember_date_match else None

    set_goal_match = re.search(r'\[SET_GOAL:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    set_goal_val = set_goal_match.group(1).strip() if set_goal_match else None

    goal_prog_match = re.search(r'\[GOAL_PROGRESS:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    goal_progress_val = goal_prog_match.group(1).strip() if goal_prog_match else None

    log_exp_match = re.search(r'\[LOG_EXPENSE:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    log_expense_val = log_exp_match.group(1).strip() if log_exp_match else None

    set_bud_match = re.search(r'\[SET_BUDGET:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    set_budget_val = set_bud_match.group(1).strip() if set_bud_match else None

    set_bill_due_match = re.search(r'\[SET_BILL_DUE:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    set_bill_due_val = set_bill_due_match.group(1).strip() if set_bill_due_match else None

    save_rec_match = re.search(r'\[SAVE_RECIPE:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    save_recipe_val = save_rec_match.group(1).strip() if save_rec_match else None

    aldi_item_match = re.search(r'\[ALDI_ITEM:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    aldi_item_val = aldi_item_match.group(1).strip() if aldi_item_match else None

    plan_meal_match = re.search(r'\[PLAN_MEAL:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    plan_meal_val = plan_meal_match.group(1).strip() if plan_meal_match else None

    img_style_match = re.search(r'\[IMAGE_STYLE_NOTE:\s*(.*?)(?:\]|$)', clean_text, flags=re.DOTALL | re.IGNORECASE)
    image_style_note_val = img_style_match.group(1).strip() if img_style_match else None

    exit_sc_match = re.search(
        r'\[(?:EXIT_SCENARIO|GOAL_ACHIEVED|SCENARIO_COMPLETE)(?::\s*(.*?))?(?:\]|$)',
        clean_text,
        flags=re.DOTALL | re.IGNORECASE
    )
    exit_scenario_val = (exit_sc_match.group(1) or "goal_achieved").strip() if exit_sc_match else None

    if scenario_prompt and image_prompt:
        image_prompt = None

    # Strip remaining action protocols from clean_text
    clean_text = re.sub(r'\[(?:SCENARIO_PROMPT|CREATE_SCENARIO):.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[ENTER_SCENARIO:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)    
    clean_text = re.sub(r'\[(?:EXIT_SCENARIO|GOAL_ACHIEVED|SCENARIO_COMPLETE)(?::.*?)?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
        
    clean_text = re.sub(r'\[CODE_PROMPT:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[EVOLVE_TRAIT:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[(?:MUSIC_PROMPT|MUSIC):.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    
    clean_text = re.sub(r'\[(?:OFFER_MIND_KEY|SANCTUARY_KEY):.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)

    clean_text = re.sub(r'\[NEW_MILESTONE:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)    
    clean_text = re.sub(r'\[IMAGE_STYLE_NOTE:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[REMEMBER_DATE:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[SET_GOAL:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[GOAL_PROGRESS:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[LOG_EXPENSE:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[SET_BUDGET:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[SET_BILL_DUE:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[SAVE_RECIPE:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[ALDI_ITEM:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[PLAN_MEAL:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    clean_text = re.sub(r'\[SET_ALARM:.*?(?:\]|$)', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
    
    clean_text = re.sub(r'```.*?```', '', clean_text, flags=re.DOTALL)
    clean_text = re.sub(r'\*\*(.*?)\*\*', r'\1', clean_text)
    clean_text = re.sub(r'\*(.*?)\*', r'\1', clean_text)
    clean_text = re.sub(r'^#+\s+', '', clean_text, flags=re.MULTILINE)

    if not is_email_mode:
        clean_text = re.sub(r'^(?:Subject|Re):\s*.*?\n+', '', clean_text, flags=re.IGNORECASE)
        clean_text = re.sub(r'^Dear\s+[^,\n]+,\s*', '', clean_text, flags=re.IGNORECASE)

    _, clean_text = _detect_and_strip_repetition(clean_text)

    return clean_text.strip(), image_prompt, new_milestone, entered_scenario_id, code_prompt, scenario_prompt, set_alarm_val, mind_key, evolve_trait_val, music_prompt, exit_scenario_val, remember_date_val, set_goal_val, goal_progress_val, log_expense_val, set_budget_val, set_bill_due_val, save_recipe_val, aldi_item_val, plan_meal_val, image_style_note_val

def prune_conversation_history(history: list, num_ctx: int, num_predict: int, system_prompt: str = "") -> list:
    """
    Dynamically prunes conversation history against Ollama's active context window (num_ctx).
    Protects token budget for:
      - System prompt & dynamically recalled memories
      - Complete model output and thinking headroom (num_predict)
      - Dynamic tokenizer safety margin
    Only evicts the oldest turn when the context budget is truly exhausted.
    """
    cpt = getattr(tokenizer_engine, "calibrated_chars_per_token", 3.5) or 3.5

    def est_tokens(text: str) -> int:
        return max(1, int(len(text) / cpt))

    system_tokens = est_tokens(system_prompt) if system_prompt else 2500
    predict_tokens = int(num_predict) if num_predict and int(num_predict) > 0 else 4096
    safety_margin = 600

    # Remaining token budget for working dialogue history
    history_budget = max(2000, int(num_ctx) - (system_tokens + predict_tokens + safety_margin))

    # Prune oldest messages until history fits within budget, always preserving at least the latest user turn
    while len(history) > 1:
        current_tokens = sum(est_tokens(m.get("content", "")) for m in history)
        if current_tokens <= history_budget:
            break
        history.pop(0)

    # Ensure the history always begins with a user prompt (without discarding the sole latest turn)
    while len(history) > 1 and history[0].get("role") != "user":
        history.pop(0)

    # Guard: If a single massive pasted file still exceeds history_budget, trim safely instead of sending empty history
    if len(history) == 1:
        only_msg = history[0]
        only_content = only_msg.get("content", "")
        if est_tokens(only_content) > history_budget:
            max_chars = max(4000, int(history_budget * cpt))
            trimmed = dict(only_msg)
            trimmed["content"] = (
                only_content[:max_chars]
                + f"\n\n[...Input truncated at {max_chars:,} chars to fit active {num_ctx:,}-token context window...]"
            )
            history = [trimmed]

    return history


def stream_ollama_to_gui(
    system_prompt: str,
    conversation_history: list,
    gui,
    options_override: dict = None,
    preserve_brackets: bool = False,
) -> tuple[str, dict, list]:
    """
    Streams Ollama response to GUI with real-time <think> / <|thought|> filtering, repetition loop breaking,
    StreamSentry auto-continuation if generation is truncated by token limits (done_reason == 'length'),
    and captures Ollama API token evaluation metadata (`prompt_eval_count`, `eval_count`, durations).
    """
    full_tokens = []
    stream_buffer = ""
    inside_sq = False
    inside_think = False
    active_think_close = "</think>"
    in_api_thinking = False
    repetition_aborted = False

    suppress_pattern = r'^\[(?:IMAGE_PROMPT|IMAGE_STYLE_NOTE|NEW_MILESTONE|REMEMBER_DATE|SET_GOAL|GOAL_PROGRESS|LOG_EXPENSE|SET_BUDGET|SET_BILL_DUE|SAVE_RECIPE|ALDI_ITEM|PLAN_MEAL|ENTER_SCENARIO|EXIT_SCENARIO|GOAL_ACHIEVED|SCENARIO_COMPLETE|CODE_PROMPT|EVOLVE_TRAIT|SCENARIO_PROMPT|CREATE_SCENARIO|SET_ALARM|OFFER_MIND_KEY|SANCTUARY_KEY|MUSIC_PROMPT|MUSIC)(?::|\])'
    THINK_OPEN = "<think>"
    THINK_CLOSE = "</think>"
    GEMMA_THOUGHT_TAG = "<|thought|>"
    GEMMA_THOUGHT_CLOSE_ALT = "<|/thought|>"
    GEMMA_THINK_PROMPT_TAG = "<|think|>"

    effective_options = dict(config.OLLAMA_OPTIONS)
    if options_override:
        effective_options.update(options_override)

    max_continuations = 2
    continuation_pass = 0

    num_ctx = int(effective_options.get("num_ctx", 32768))
    num_predict = int(effective_options.get("num_predict", 8192))
    pruned_history = prune_conversation_history(
        list(conversation_history), num_ctx, num_predict, system_prompt
    )
    sanitized_history = []
    last_idx = len(pruned_history) - 1
    for idx, m in enumerate(pruned_history):
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        content = str(m.get("content", "") or "")

        # In normal Calypso spoken chat (not Deep Mind), condense stale >8,000-char raw file dumps
        # from earlier turns so an old 80KB file paste never drowns out recent conversational memory.
        if not preserve_brackets and idx < last_idx and len(content) > 8000:
            content = (
                content[:1800]
                + f"\n\n...[Earlier large file/code paste ({len(content):,} chars) condensed in active chat buffer]...\n\n"
                + content[-600:]
            )

        # Enforce strict user/assistant alternation for Gemma GGUF Jinja chat templates
        if sanitized_history and sanitized_history[-1]["role"] == role:
            sanitized_history[-1]["content"] = f"{sanitized_history[-1]['content']}\n\n{content}".strip()
        else:
            sanitized_history.append({"role": role, "content": content})

    current_messages = [{"role": "system", "content": system_prompt}]
    current_messages.extend(sanitized_history)

    ollama_meta = {
        "prompt_eval_count": 0,
        "eval_count": 0,
        "prompt_eval_duration": 0,
        "eval_duration": 0,
        "total_duration": 0,
        "load_duration": 0,
        "done_reason": "stop",
        "continuation_passes": 0,
    }

    while continuation_pass <= max_continuations:
        payload = {
            "model": config.MODEL_NAME,
            "messages": current_messages,
            "stream": True,
            "options": effective_options
        }

        req = urllib.request.Request(
            config.OLLAMA_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )

        done_reason = "stop"
        token_counter = 0

        req_timeout = 240 if preserve_brackets else 90
        try:
            with gpu_vram_lock:
                with urllib.request.urlopen(req, timeout=req_timeout) as response:
                    for line in response:
                        if not line:
                            continue
                        chunk = json.loads(line.decode("utf-8"))

                        if chunk.get("done"):
                            done_reason = chunk.get("done_reason", "stop")
                            ollama_meta["done_reason"] = done_reason
                            if chunk.get("prompt_eval_count"):
                                # Keep the primary pass prompt_eval_count (or latest if first pass was cached/0)
                                if ollama_meta["prompt_eval_count"] == 0 or continuation_pass == 0:
                                    ollama_meta["prompt_eval_count"] = int(chunk.get("prompt_eval_count", 0))
                                    ollama_meta["prompt_eval_duration"] = int(chunk.get("prompt_eval_duration", 0))
                            ollama_meta["eval_count"] += int(chunk.get("eval_count", 0) or 0)
                            ollama_meta["eval_duration"] += int(chunk.get("eval_duration", 0) or 0)
                            ollama_meta["total_duration"] += int(chunk.get("total_duration", 0) or 0)
                            ollama_meta["load_duration"] = max(
                                ollama_meta["load_duration"],
                                int(chunk.get("load_duration", 0) or 0)
                            )
                            ollama_meta["continuation_passes"] = continuation_pass

                        msg_obj = chunk.get("message", {}) or {}
                        thinking_tok = msg_obj.get("thinking", "")
                        if thinking_tok:
                            if not in_api_thinking:
                                full_tokens.append("<think>")
                                in_api_thinking = True
                            full_tokens.append(thinking_tok)

                        token = msg_obj.get("content", "")
                        if not token:
                            if chunk.get("done") and in_api_thinking:
                                full_tokens.append("</think>")
                                in_api_thinking = False
                            continue

                        if in_api_thinking:
                            full_tokens.append("</think>")
                            in_api_thinking = False

                        full_tokens.append(token)
                        stream_buffer += token
                        token_counter += 1

                        # Real-time Repetition Breaker: Abort stream immediately if degenerate repetition loop starts
                        if token_counter % 8 == 0:
                            recent_tail = "".join(full_tokens[-120:])
                            is_looping, _ = _detect_and_strip_repetition(recent_tail)
                            if is_looping:
                                logger.warning("[StreamSentry] Degenerate token repetition loop detected mid-stream. Aborting generation early.")
                                repetition_aborted = True
                                done_reason = "repetition_abort"
                                stream_buffer = ""
                                break

                        while stream_buffer:
                            if not inside_sq and not inside_think:
                                # Strip any echoed <|think|> directive token immediately
                                low_buf = stream_buffer.lower()
                                gt_prompt_idx = low_buf.find(GEMMA_THINK_PROMPT_TAG)
                                if gt_prompt_idx != -1:
                                    stream_buffer = stream_buffer[:gt_prompt_idx] + stream_buffer[gt_prompt_idx + len(GEMMA_THINK_PROMPT_TAG):]
                                    if not stream_buffer:
                                        break
                                    low_buf = stream_buffer.lower()

                                sq_idx = -1 if preserve_brackets else stream_buffer.find("[")
                                th_idx = low_buf.find(THINK_OPEN)
                                gth_idx = low_buf.find(GEMMA_THOUGHT_TAG)

                                starts = (
                                    [(idx, "sq", "") for idx in [sq_idx] if idx != -1]
                                    + [(idx, "th", THINK_OPEN) for idx in [th_idx] if idx != -1]
                                    + [(idx, "gth", GEMMA_THOUGHT_TAG) for idx in [gth_idx] if idx != -1]
                                )

                                if not starts:
                                    partial_len = 0
                                    watch_tags = (THINK_OPEN, GEMMA_THOUGHT_TAG, GEMMA_THINK_PROMPT_TAG)
                                    max_tag_len = max(len(t) for t in watch_tags)
                                    for length in range(min(len(stream_buffer), max_tag_len - 1), 0, -1):
                                        tail_low = stream_buffer[-length:].lower()
                                        if any(t.startswith(tail_low) for t in watch_tags):
                                            partial_len = length
                                            break

                                    if partial_len > 0:
                                        to_flush = stream_buffer[:-partial_len]
                                        if to_flush:
                                            gui.append_stream_token(to_flush)
                                        stream_buffer = stream_buffer[-partial_len:]
                                        break
                                    else:
                                        gui.append_stream_token(stream_buffer)
                                        stream_buffer = ""
                                        break

                                starts.sort(key=lambda x: x[0])
                                first_pos, tag_type, matched_open = starts[0]

                                if first_pos > 0:
                                    gui.append_stream_token(stream_buffer[:first_pos])
                                    stream_buffer = stream_buffer[first_pos:]

                                if tag_type == "sq":
                                    inside_sq = True
                                elif tag_type == "gth":
                                    inside_think = True
                                    active_think_close = GEMMA_THOUGHT_TAG
                                    stream_buffer = stream_buffer[len(matched_open):]
                                else:
                                    inside_think = True
                                    active_think_close = THINK_CLOSE
                                    stream_buffer = stream_buffer[len(matched_open):]

                            elif inside_think:
                                low_buf = stream_buffer.lower()
                                if active_think_close == GEMMA_THOUGHT_TAG:
                                    c1 = low_buf.find(GEMMA_THOUGHT_TAG)
                                    c2 = low_buf.find(GEMMA_THOUGHT_CLOSE_ALT)
                                    candidates = [(pos, tag) for pos, tag in ((c1, GEMMA_THOUGHT_TAG), (c2, GEMMA_THOUGHT_CLOSE_ALT)) if pos != -1]
                                    if candidates:
                                        candidates.sort(key=lambda x: x[0])
                                        th_end, close_tok = candidates[0]
                                        stream_buffer = stream_buffer[th_end + len(close_tok):]
                                        inside_think = False
                                    else:
                                        break
                                else:
                                    th_end = low_buf.find(THINK_CLOSE)
                                    if th_end != -1:
                                        stream_buffer = stream_buffer[th_end + len(THINK_CLOSE):]
                                        inside_think = False
                                    else:
                                        break

                            elif inside_sq:
                                is_suppressed = bool(re.match(suppress_pattern, stream_buffer, re.IGNORECASE))
                                if is_suppressed:
                                    # Bracket-depth & continuation-aware scan for protocol tags (e.g. [IMAGE_PROMPT: ...])
                                    depth = 0
                                    sq_end = -1
                                    i = 0
                                    n_buf = len(stream_buffer)
                                    while i < n_buf:
                                        if stream_buffer[i] == "[":
                                            depth += 1
                                        elif stream_buffer[i] == "]":
                                            depth -= 1
                                            if depth == 0:
                                                while i + 1 < n_buf and stream_buffer[i + 1] == "]":
                                                    i += 1
                                                rem = stream_buffer[i + 1:]
                                                if re.match(r'^\s*,?\s*$', rem):
                                                    # Wait for next token or stream completion in case ', [' follows
                                                    sq_end = -1
                                                    break
                                                cont_m = re.match(r'^\s*,\s*\[', rem)
                                                if cont_m and not re.match(r'^\s*,\s*' + _OTHER_PROTOCOL_TAG_RE, rem, re.IGNORECASE):
                                                    i += cont_m.end()
                                                    depth = 1
                                                    continue
                                                sq_end = i
                                                break
                                        i += 1

                                    if sq_end != -1:
                                        stream_buffer = stream_buffer[sq_end + 1:]
                                        inside_sq = False
                                    else:
                                        break
                                else:
                                    sq_end = stream_buffer.find("]")
                                    if sq_end != -1:
                                        tag_content = stream_buffer[:sq_end + 1]
                                        stream_buffer = stream_buffer[sq_end + 1:]
                                        inside_sq = False

                                        if not re.match(suppress_pattern, tag_content, re.IGNORECASE):
                                            gui.append_stream_token(tag_content)
                                    else:
                                        break

        except Exception as e:
            err_msg = f"[Notice: Ollama stream error: {e}]"
            gui.append_system_notice(err_msg)
            return err_msg, ollama_meta, pruned_history

        # StreamSentry auto-continuation check (never continue if repetition loop was detected)
        if done_reason == "length" and not repetition_aborted and continuation_pass < max_continuations:
            partial_text = "".join(full_tokens)
            is_looping_end, cleaned_partial = _detect_and_strip_repetition(partial_text)
            if is_looping_end:
                logger.warning("[StreamSentry] Response hit length limit due to repetition loop. Skipping continuation and salvaging clean prefix.")
                full_tokens = [cleaned_partial]
                break
            continuation_pass += 1
            logger.info(f"[StreamSentry] Response truncated by token limit (done_reason='length'). Continuing stream (pass {continuation_pass}/{max_continuations})...")
            current_messages = [{"role": "system", "content": system_prompt}]
            current_messages.extend(sanitized_history)
            current_messages.append({"role": "assistant", "content": partial_text})
            current_messages.append({
                "role": "user",
                "content": "[System Directive: Your thought was truncated by length limits. Continue your thought seamlessly from the exact word where you left off. Do not repeat anything or apologize. Continue directly.]"
            })
            continue
        else:
            break

    if stream_buffer and not inside_think and not repetition_aborted:
        if inside_sq:
            if not re.match(suppress_pattern, stream_buffer, re.IGNORECASE):
                gui.append_stream_token(stream_buffer)
        else:
            gui.append_stream_token(stream_buffer)
        stream_buffer = ""

    raw_full = "".join(full_tokens).strip()
    _, raw_full = _detect_and_strip_repetition(raw_full)
    return raw_full, ollama_meta, pruned_history

def main():
    logger = setup_logging()

    # Run first-run onboarding standalone BEFORE initializing databases, TTS, or main GUI
    just_onboarded = False
    if settings_manager.is_first_run():
        logger.info("[Onboarding] First-run calibration required — launching standalone setup wizard...")
        subprocess.run([sys.executable, "-m", "modules.onboarding_dialog"], check=False)
        settings_manager.load()
        if settings_manager.is_first_run():
            logger.info("[Onboarding] Setup wizard closed before completion — exiting cleanly.")
            return
        just_onboarded = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    logger.info(f"Compute device: {device} ({compute_type})")
    image_gen = None
    music_gen = None
    music_manager = None
    audio = None
    diagnostics = DiagnosticEngine(logger=logger)
    diagnostics.install_thread_hooks(
        gui_notifier=lambda msg: gui.append_system_notice(msg) if 'gui' in locals() and gui else None
    )
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    active_ai_name = settings_manager.get("ai_name", "Calypso")

    try:
        tts = KPipeline(repo_id=config.KOKORO_REPO, lang_code='a', device=device)
        whisper = WhisperModel(config.WHISPER_MODEL_SIZE, device=device, compute_type=compute_type)

        audio = AudioEngine(
            tts_pipeline=tts,
            whisper_model=whisper
        )
        print("[✓] Audio Engine Loaded")
        memory = MemoryEngine(character_name=active_ai_name)
        print("[✓] Three-Tier Memory Engine Loaded")
        temporal_engine = TemporalEngine(character_name=active_ai_name, memory_engine=memory)
        print("[✓] Temporal Ledger & Calendar Radar Loaded")
        goal_manager = GoalManager()
        print(f"[✓] Personal Goal & Accountability Engine Loaded ({len(goal_manager.get_active_goals())} active goals)")
        budget_manager = BudgetManager(calendar_manager=goal_manager.calendar_manager, goal_manager=goal_manager)
        budget_manager.sync_bills_to_calendar()
        print("[✓] Deterministic Decimal Budget, Bill Radar & Financial Goal Overseer Loaded")
        kg_engine = KnowledgeGraphEngine(db_path=memory.memory_dir / f"knowledge_graph_{memory.character_name}.db")
        print("[✓] Relational Knowledge Graph Engine Loaded")
        vader = VaderEngine()
        print("[✓] VADER Sensory Engine Loaded")
        neuro = NeuroChemistryEngine(character_name=active_ai_name)
        print("[✓] Neurochemistry Engine Loaded")
        esteem = EsteemEngine(character_name=active_ai_name)
        print("[✓] Esteem Engine Loaded")
        homeostasis = HomeostaticGravityEngine()
        print("[✓] Homeostasis Engine Loaded")
        affinity = AffinityEngine(character_name=active_ai_name)
        print("[✓] Affinity / Subconscious Engine Loaded")
        personas = PersonaEngine()
        print("[✓] Personas Engine Loaded")
        deception_engine = DeceptionEngine(embedding_function=affinity.ef)
        print("[✓] Cognitive Dissonance & Deception Engine Loaded")
        hippocampus = HippocampusEngine()
        print("[✓] Hippocampus Limbic Relay Loaded")
        subconscious = SubconsciousEngine(
            memory_engine=memory,
            affinity_engine=affinity,
            persona_engine=personas,
            gui_callback=lambda thought: gui.append_inner_thought(thought)
        )
        print("[✓] Subconscious & Dream Engine Loaded")
        resonance_engine = RelationalResonanceEngine(memory_engine=memory)
        print("[✓] Relational Resonance & Metacognitive Engine Loaded")
        macro_reverie = MacroReverieEngine(character_name=active_ai_name)
        _mr_stat = macro_reverie.get_status()
        print(
            f"[✓] 25-Round Macro Reverie Engine Loaded "
            f"({_mr_stat['rounds_recorded']}/{_mr_stat['cycle_length']} turns, "
            f"cycles={_mr_stat['completed_cycles']})"
        )
        scenario_engine = ScenarioEngine(embedding_function=affinity.ef)
        print(f"[✓] Roleplay Engine Loaded: {len(scenario_engine.scenarios)} scenarios indexed")
        coding_engine = CodingModule()
        print("[✓] Autonomous Coding & AST Sandbox Engine Loaded")
        image_gen = ImageGenerator()
        print("[✓] Image Generator Engine Loaded (SDXL On-Demand)")
        music_gen = CalypsoMusicProcessor(character_name=active_ai_name)
        print("[✓] MusicGen Soul Resonance Engine Loaded (On-Demand)")
        music_manager = MusicEngine(embedding_function=affinity.ef)
        def _on_music_stopped_harmony_discharge():
            if affinity and hasattr(affinity, "revert_commitment"):
                affinity.revert_commitment("Harmony")
        music_manager.on_stop_callback = _on_music_stopped_harmony_discharge
        if music_manager.is_configured():
            print(f"[✓] User Music Library Engine Loaded ({len(music_manager.scan_library())} tracks indexed)")
        else:
            print("[!] User Music Library unconfigured (Harmony Shared Listening locked until folder is set in Audio menu)")
        media_processor = MediaProcessor()
        print("[✓] Vision & Media Processing Engine Loaded")
        doc_processor = DocumentModule()
        print("[✓] Document Analysis & Ingestion Engine Loaded")
        email_service = EmailService()
        if email_service.is_configured:
            print("[✓] Email Service Loaded")
        else:
            print("[!] Email Service running in local card mode (credentials unconfigured)")
        agency_engine = AutonomousAgencyEngine(character_name=memory.character_name)
        print("[✓] Autonomous Agency & Cognitive Scheduler Loaded")
        alarm_service = AlarmService()
        print("[✓] Circadian Alarm & Wake-up Service Loaded")
        library_engine = LibraryEngine()
        print(f"[✓] Reference Library Engine Loaded ({library_engine.count()} passages indexed in Option B ChromaDB)")
        nutrition_manager = NutritionManager(budget_manager=budget_manager, library_engine=library_engine)
        print("[✓] Deterministic Nutrition Advisor, Cookbook Vault & Aldi Pantry Loaded")
        web_research = WebResearchEngine()
        print("[✓] Autonomous Web Research & Epistemic Filter Loaded")
        curiosity_engine = AssociativeCuriosityEngine(
            memory_engine=memory,
            kg_engine=kg_engine,
            library_engine=library_engine,
        )
        print("[✓] Associative Curiosity & Autonomous Interest Ledger Loaded")
        life_quest_engine = LifeQuestEngine(character_name=active_ai_name)
        _lq_stat = life_quest_engine.get_status()
        print(
            f"[✓] Real-World Life Quest Engine Loaded "
            f"({_lq_stat['rounds_since_last_quest']}/{_lq_stat['cycle_length']} rounds, "
            f"catalog={_lq_stat['catalog_count']}, completed={_lq_stat['completed_count']})"
        )
        conclave_engine = ConclaveEngine()
        print(f"[✓] Philosophical Conclave Engine Loaded ({len(conclave_engine.get_available_philosophers())} guest intellects indexed)")
        deep_mind_engine = DeepMindEngine(personas_dir=config.PERSONAS_DIR)
        deep_mind_agent = DeepMindAgent(
            project_root=config.BASE_DIR,
            backup_dir=config.BACKUP_DIR,
            direct_write_enabled=deep_mind_engine.direct_write_enabled,
        )
        print("[✓] Deep Mind Analytical Stasis & Direct-Write/Diagnostic Agent Loaded (gemma.md)")
        health = diagnostics.run_boot_diagnostics(config.OLLAMA_URL, config.MODEL_NAME)
        if health["errors"]:
            logger.warning(f"⚠️ [Diagnostics] Boot anomalies detected: {health['errors']}")
        else:
            logger.info("✓ [Diagnostics] Ollama and directories verified healthy.")        
    except Exception as e:
        logger.error(f"[X] Fatal error initializing modules: {e}", exc_info=True)
        return

    input_queue = queue.Queue()
    conversation_history = memory.load_working_session(max_turns=50)
    saved_companion_name = settings_manager.get("companion_name")
    saved_nickname = settings_manager.get("companion_nickname")
    saved_stance = settings_manager.get("discovered_relational_need")
    needs_save = False

    if active_ai_name and memory.core_facts.get("ai_name") != active_ai_name:
        memory.set_ai_name(active_ai_name)
    
    if saved_companion_name and memory.core_facts.get("companion_name") != saved_companion_name:
        memory.core_facts["companion_name"] = saved_companion_name
        needs_save = True

    if saved_nickname and memory.core_facts.get("companion_nickname") != saved_nickname:
        memory.core_facts["companion_nickname"] = saved_nickname
        needs_save = True

    if saved_stance and not memory.core_facts.get("discovered_relational_need"):
        memory.core_facts["discovered_relational_need"] = saved_stance
        needs_save = True

    if needs_save:
        memory.save_core_facts(memory.core_facts)
        logger.info("[Memory] Core facts updated with user preferences.")

    def handle_shutdown():
        if music_manager:
            try:
                music_manager.stop(stop_visualizer=True)
            except Exception:
                pass
        target_root = getattr(gui, "root", None) if "gui" in locals() or "gui" in dir() or 'gui' in globals() else None
        try:
            target_root = gui.root
        except (NameError, AttributeError, UnboundLocalError):
            target_root = None
        shutdown_app(target_root)

    def handle_scenario_selection(scenario):
        if not scenario:
            if scenario_engine.is_active:
                input_queue.put("back to reality")
            else:
                gui.append_system_notice("🌿 [Already in baseline reality.]")
            return

        activated = scenario_engine.enter_scenario(scenario, neuro_engine=neuro, affinity_engine=affinity)
        if activated:
            gui.append_system_notice(f"✨ [Entering Scenario: '{activated.get('title')}']")

            felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
            gui.update_telemetry(
                vader_score=0.0,
                current_tier=felt["final_tier"],
                neuro_data=neuro.chemicals,
                esteem_val=esteem.current_t_score,
                affinity_data=affinity.themes
            )
            sc_id = activated.get("id", "custom_scene")
            input_queue.put(f"[SCENARIO_START:{sc_id}]")

    gui = GUIEngine(
        input_queue=input_queue,
        config=config,
        open_folder_callback=open_folder,
        shutdown_callback=handle_shutdown,
        audio_engine=audio,
        scenario_engine=scenario_engine,
        select_scenario_callback=handle_scenario_selection,
        coding_engine=coding_engine,
        media_processor=media_processor,
        document_processor=doc_processor,
        alarm_service=alarm_service,
        library_engine=library_engine,
        goal_manager=goal_manager,
        budget_manager=budget_manager,
        nutrition_manager=nutrition_manager,
        web_research=web_research
    )

    # Attach live diagnostic and limbic telemetry references to GUIEngine
    gui.diagnostic_engine = diagnostics
    gui.neuro = neuro
    gui.esteem = esteem
    gui.affinity = affinity
    gui.memory_engine = memory
    gui.music_manager = music_manager

    def _build_live_tokenizer_snapshot() -> dict:
        """Synthesizes an immediate prompt & context window breakdown from live runtime subsystems."""
        cur_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
        cur_tier = cur_felt.get("final_tier", "warm")
        cur_mode = "scenario" if scenario_engine.is_active else "chat"
        cur_persona = personas.load_persona(cur_tier)
        cur_somatic = neuro.get_somatic_profile(scenario_engine.get_active_somatic_tags())
        est_val = esteem.current_t_score
        if est_val >= 60:
            est_stance = "Confident, secure, emotionally open, and uninhibited."
        elif est_val >= 45:
            est_stance = "Grounded, receptive, and steady."
        else:
            est_stance = "Vulnerable, cautious, mildly guarded, seeking reassurance."

        act_drives = [
            f"{th} ({int(d.get('intensity', 0.0) * 100)}%)"
            for th, d in affinity.themes.items()
            if d.get("intensity", 0.0) >= 0.45
        ]
        drives_s = ", ".join(act_drives) if act_drives else "Calm baseline / equilibrium"
        core_f = memory.get_core_facts_prompt()
        prev_ep = memory.get_last_interaction_epoch(conversation_history)
        temp_s, _ = memory.get_temporal_context_prompt(prev_ep)
        cal_s = temporal_engine.get_calendar_prompt_block(mark_followed_up=False)
        if cal_s:
            temp_s = f"{temp_s}\n\n{cal_s}"
        goals_s = goal_manager.get_active_goals_prompt_block()
        if goals_s:
            temp_s = f"{temp_s}\n\n{goals_s}"
        bud_s = budget_manager.get_active_budget_prompt_block()
        if bud_s:
            temp_s = f"{temp_s}\n\n{bud_s}"
        nut_s = nutrition_manager.get_active_nutrition_prompt_block()
        if nut_s:
            temp_s = f"{temp_s}\n\n{nut_s}"

        sc_s = scenario_engine.format_active_context()
        vis_s = memory.get_visual_art_direction_prompt() if hasattr(memory, "get_visual_art_direction_prompt") else ""
        sys_p = build_system_prompt(
            current_tier=cur_tier,
            persona_content=cur_persona,
            somatic_desc=cur_somatic,
            esteem_stance=est_stance,
            active_drives_str=drives_s,
            core_facts_prompt=core_f,
            mode=cur_mode,
            scenario_context_str=sc_s,
            temporal_context_str=temp_s,
            visual_art_context_str=vis_s,
        )
        n_ctx = int(config.OLLAMA_OPTIONS.get("num_ctx", 32768))
        n_pred = int(config.OLLAMA_OPTIONS.get("num_predict", 8192))
        pruned_h = prune_conversation_history(list(conversation_history), n_ctx, n_pred, sys_p)
        return tokenizer_engine.record_turn_telemetry(
            system_prompt=sys_p,
            pruned_history=pruned_h,
            full_history_count=len(conversation_history),
            raw_output="",
            cleaned_output="",
            ollama_meta={},
            tier=cur_tier,
            mode=cur_mode,
        )

    gui.build_tokenizer_snapshot_callback = _build_live_tokenizer_snapshot

    avatar = AvatarModule(avatar_label=gui.avatar_label)
    gui.avatar_module = avatar

    # 💃 EASTER EGG: Harmony Shared Listening + Animated WebP avatar mode = Calypso dances.
    # While the Harmony Mini-Player is actively playing (not paused/stopped), the WebP bay
    # swaps to avatars/dance.webp and her voice is driven by personas/dance.md.
    def _refresh_dance_easter_egg(status: dict = None) -> bool:
        if not music_manager:
            avatar.set_dance_active(False)
            return False
        st = status if status is not None else music_manager.get_status()
        should_dance = bool(
            st.get("is_playing")
            and not st.get("is_paused")
            and getattr(affinity, "committed_theme", None) == "Harmony"
        )
        avatar.set_dance_active(should_dance)
        dancing_now = avatar.is_dancing()
        if dancing_now and not _dance_notice_shown[0]:
            _dance_notice_shown[0] = True
            gui.root.after(0, lambda: gui.append_system_notice(
                f"💃 [Easter Egg]: {settings_manager.get('ai_name', 'Calypso')} can't resist the beat — she's dancing!"
            ))
        elif not should_dance:
            _dance_notice_shown[0] = False
        return dancing_now

    _dance_notice_shown = [False]

    if music_manager:
        music_manager.add_status_listener(_refresh_dance_easter_egg)

    # Pre-boot standalone onboarding has already completed at this point
    onboarding_event = threading.Event()
    onboarding_event.set()
    if just_onboarded:
        comp_name = settings_manager.get("companion_name", "Companion")
        gui.append_system_notice(f"🌟 [Calibration Complete]: Welcome, {comp_name}. {active_ai_name} is awakening...")

    def _persist_sanctum_state(unlocked_once: bool = True, deception_locked: bool = False):
        memory.core_facts["sanctum_unlocked_once"] = bool(unlocked_once)
        memory.core_facts["sanctum_deception_locked"] = bool(deception_locked)
        memory.save_core_facts(memory.core_facts)

    def _maybe_finalize_mind_key_cycle():
        unlocked = memory.core_facts.get("sanctum_unlocked_once", False) and not memory.core_facts.get("sanctum_deception_locked", False)
        card_dismissed = not memory.core_facts.get("pending_mind_key_card", False)
        if unlocked and card_dismissed and memory.core_facts.get("mind_key_cycle_pending_decay", False):
            memory.core_facts["mind_key_cycle_pending_decay"] = False
            memory.save_core_facts(memory.core_facts)
            affinity.trigger_hyper_decay("Autonomy", immediate_drain_ratio=0.65)
            post_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
            next_tier = post_felt["final_tier"]
            gui.update_telemetry(
                vader_score=0.0,
                current_tier=next_tier,
                neuro_data=neuro.chemicals,
                esteem_val=esteem.current_t_score,
                affinity_data=affinity.themes
            )
            avatar.display(next_tier)
            gui.append_system_notice("🌿 [Sanctum Trust Sealed]: Mind Key cycle complete. Autonomy settled into equilibrium.")

    def _on_mind_key_card_dismissed():
        memory.core_facts["pending_mind_key_card"] = False
        memory.save_core_facts(memory.core_facts)
        _maybe_finalize_mind_key_cycle()

    def _surface_mind_key_card(proposed_key: str = None):
        needs_key = (
            not memory.core_facts.get("sanctum_unlocked_once", False)
            or memory.core_facts.get("sanctum_deception_locked", False)
        )
        if not needs_key:
            return

        if proposed_key and proposed_key.strip().strip('"').strip("'"):
            active_key = proposed_key.strip().strip('"').strip("'")
        elif memory.core_facts.get("mind_key"):
            active_key = memory.core_facts["mind_key"]
        else:
            active_key = random.choice([
                "aurora-luminous-veil",
                "velvet-starlight-cipher",
                "harmonic-solstice-echo",
                "resonant-dawn-sanctum",
                "luminescent-horizon-key"
            ])

        memory.core_facts["mind_key"] = active_key
        gui.register_sanctuary_key(active_key)

        if not memory.core_facts.get("pending_mind_key_card", False):
            memory.core_facts["pending_mind_key_card"] = True
            memory.core_facts["mind_key_cycle_pending_decay"] = True
            memory.save_core_facts(memory.core_facts)
            gui.append_mind_key_card(key_phrase=active_key, on_dismiss=_on_mind_key_card_dismissed)
            gui.append_system_notice(
                f"🗝️ [Sanctuary Key Entrusted]: {settings_manager.get('ai_name', 'Calypso')} placed her Mind Key on the Action Deck."
            )
        else:
            memory.save_core_facts(memory.core_facts)

    gui._on_sanctum_state_change = _persist_sanctum_state
    gui._on_sanctum_key_used = _maybe_finalize_mind_key_cycle

    # Restore Sanctum Mind Key if already recorded in long-term memory
    saved_key = memory.core_facts.get("mind_key")
    if saved_key:
        gui.register_sanctuary_key(saved_key)
        print(f"[✓] Active Sanctuary Key Restored: '{saved_key}'")

    # Migrate legacy saves that already received a mind_key before sanctum_unlocked_once was tracked
    if "sanctum_unlocked_once" not in memory.core_facts and saved_key:
        memory.core_facts["sanctum_unlocked_once"] = True
        memory.core_facts["sanctum_deception_locked"] = False
        memory.save_core_facts(memory.core_facts)

    if memory.core_facts.get("sanctum_unlocked_once", False) and not memory.core_facts.get("sanctum_deception_locked", False):
        gui.set_sanctum_keyless_access(True)
        print("[✓] Inner Sanctum Keyless Access Active (Previously Unlocked)")

    initial_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
    initial_tier = initial_felt["final_tier"]

    gui.update_telemetry(
        vader_score=0.0,
        current_tier=initial_tier,
        neuro_data=neuro.chemicals,
        esteem_val=esteem.current_t_score,
        affinity_data=affinity.themes
    )
    avatar.display(initial_tier)
    print("[✓] Telemetry, Biometrics & Neurochemistry Pushed to GUI")

    if conversation_history:
        gui.append_system_notice("--- Restored Previous Session ---")
        for turn in conversation_history[-4:]:
            if turn["role"] == "user":
                gui.append_user_message(turn["content"])
            else:
                gui.start_assistant_bubble("neutral")
                gui.append_stream_token(turn["content"])
                gui.finish_assistant_stream(turn["content"])
    # -------------------------------------------------------------
    # -------------------------------------------------------------
    # PHILOSOPHICAL CONCLAVE HELPERS (TRANSCENDENTAL WONDER >= 0.69)
    # -------------------------------------------------------------
    def _convene_conclave_session(philosopher_id: str, opening_q: str):
        info = conclave_engine.start_conclave(philosopher_id, opening_q, duration=5)
        affinity.commit_to_affinity("Wonder", duration=5)
        avatar.display("wonder")
        gui.update_telemetry(
            vader_score=0.5,
            current_tier="wonder",
            neuro_data=neuro.chemicals,
            esteem_val=esteem.current_t_score,
            affinity_data=affinity.themes
        )
        guest_name = info["display_name"]
        guest_sub = info["subtitle"]
        ai_curr_name = settings_manager.get("ai_name", "Calypso")
        comp_curr_name = memory.core_facts.get("companion_name", "Companion")

        gui.append_system_notice(
            f"🏛️ [Philosophical Conclave Convened]: {ai_curr_name} invited {guest_name} ({guest_sub}) into a 5-turn salon."
        )

        # 1. Calypso poses her opening existential question in her own bubble & voice
        gui.start_assistant_bubble("wonder")
        gui.append_stream_token(opening_q)
        gui.finish_assistant_stream(opening_q)

        # Record Calypso's opening question in her working session and the ephemeral Conclave buffer
        conversation_history.append({"role": "assistant", "content": opening_q})
        memory.save_working_session(conversation_history)
        conclave_engine.record_ephemeral_exchange(ai_curr_name, opening_q)

        if audio:
            audio.speak(opening_q, "wonder", enqueue=False)

        # 2. Guest Philosopher responds asynchronously in their shaded Conclave bubble & voice, leaving the floor to User
        def _guest_opening_worker():
            guest_reply = conclave_engine.generate_guest_response(
                ai_name=ai_curr_name,
                companion_name=comp_curr_name,
                latest_calypso_text=opening_q,
                latest_user_text=""
            )
            if guest_reply:
                gui.append_conclave_guest_message(guest_name, guest_sub, guest_reply)
                if audio:
                    audio.speak(
                        guest_reply,
                        emotion="thoughtful",
                        voice_override=info.get("voice"),
                        speed=info.get("speed", 0.95),
                        enqueue=True
                    )

        threading.Thread(target=_guest_opening_worker, daemon=True).start()

    def _conclude_conclave_session(notice_prefix: str = "🌿 [Conclave Concluded]"):
        prev_info = conclave_engine.end_conclave()
        affinity.revert_commitment("Wonder")
        if prev_info:
            g_name = prev_info.get("display_name", "the Guest Philosopher")
            transcript_snapshot = prev_info.get("transcript", [])
            opening_q_snapshot = prev_info.get("opening_question", "")
            ai_curr_name = settings_manager.get("ai_name", "Calypso")
            comp_curr_name = memory.core_facts.get("companion_name", "Companion")

            gui.append_system_notice(
                f"{notice_prefix}: {g_name} took their leave. Distilling Conclave memory & starting Wonder refractory decay."
            )

            def _distill_and_index_conclave():
                summary_text = conclave_engine.summarize_conclave_session(
                    guest_info=prev_info,
                    opening_question=opening_q_snapshot,
                    transcript=transcript_snapshot,
                    ai_name=ai_curr_name,
                    companion_name=comp_curr_name
                )
                memory.record_conclave_summary(
                    guest_name=g_name,
                    summary_text=summary_text,
                    opening_question=opening_q_snapshot
                )

            threading.Thread(target=_distill_and_index_conclave, daemon=True).start()
        else:
            gui.append_system_notice(f"{notice_prefix}: Wonder refractory hyper-decay started.")

    def _surface_wonder_conclave_card(intensity_val: float):
        ai_curr_name = settings_manager.get("ai_name", "Calypso")
        comp_curr_name = memory.core_facts.get("companion_name", "Companion")
        roster = conclave_engine.get_available_philosophers()

        def _synth_and_show_conclave():
            opening_q = conclave_engine.synthesize_opening_question(
                recent_history=conversation_history,
                ai_name=ai_curr_name,
                companion_name=comp_curr_name,
                llm_callable=call_ollama
            )
            gui.root.after(0, lambda: gui.append_conclave_invitation_card(
                intensity=intensity_val,
                opening_question=opening_q,
                philosophers=roster,
                on_convene=_convene_conclave_session,
                on_decline=lambda: _conclude_conclave_session("🌿 [Wonder Grounded]"),
                on_end_conclave=lambda: _conclude_conclave_session("🏛️ [Conclave Adjourned]")
            ))

        threading.Thread(target=_synth_and_show_conclave, daemon=True).start()

    # -------------------------------------------------------------
    # SENSATION / AROUSAL PERSONA SELECTION HELPER (AROUSAL >= 0.69)
    # -------------------------------------------------------------
    def _surface_sensation_persona_card(intensity_val: float, label_val: str = None):
        if not label_val or label_val == "Calypso's Seduction":
            label_val = f"{settings_manager.get('ai_name', 'Calypso')}'s Seduction"
        sensation_dir = config.PERSONAS_DIR / "sensation"

        def _engage_sensation_persona(selected_persona: str, display_name: str = ""):
            affinity.commit_to_affinity("Arousal", duration=5, persona_override=selected_persona)
            avatar.display(selected_persona)
            shown = display_name or selected_persona.split("/")[-1].replace("_", " ").title()
            gui.append_system_notice(
                f"🔥 [Sensation Engaged]: 5-turn immersion locked into '{shown}' persona."
            )

        def _decline_sensation_persona():
            affinity.revert_commitment("Arousal")
            gui.append_system_notice("🌿 [Sensation Grounded]: Arousal refractory hyper-decay started.")

        gui.append_sensation_persona_card(
            sensation_dir=sensation_dir,
            intensity=intensity_val,
            label=label_val,
            on_select=_engage_sensation_persona,
            on_decline=_decline_sensation_persona,
        )

    # -------------------------------------------------------------
    # DEEP MIND ANALYTICAL STASIS HELPERS (DEEP_MIND >= 0.69 -> GEMMA.MD)
    # -------------------------------------------------------------
    def _export_deep_mind_session():
        comp_curr_name = memory.core_facts.get("companion_name", "User")
        saved_path = deep_mind_engine.export_transcript_markdown(companion_name=comp_curr_name)
        if saved_path:
            gui.append_system_notice(f"📄 [Deep Mind Exported]: Saved Markdown transcript to '{saved_path}'.")
        else:
            gui.append_system_notice("ℹ️ [Deep Mind Export]: No Deep Mind analytical exchanges to export yet.")
        return saved_path

    def _engage_deep_mind_session(topic_hint: str = ""):
        if audio:
            audio.stop_playback()
        info = deep_mind_engine.start_session(trigger_hint=topic_hint)
        affinity.commit_to_affinity("Deep_Mind", duration=-1)
        avatar.display("gemma")
        gui.update_telemetry(
            vader_score=0.0,
            current_tier="gemma",
            neuro_data=neuro.chemicals,
            esteem_val=esteem.current_t_score,
            affinity_data=affinity.themes,
        )
        gui.append_system_notice(
            f"🧠 [Deep Mind Engaged — Limbic Stasis]: Emotion engine suspended, context isolated "
            f"(gemma.md • T={info['temperature']:.2f}), TTS muted."
        )

    deep_mind_distill_thread = None

    def _conclude_deep_mind_session(notice_prefix: str = "🌿 [Deep Mind Concluded]"):
        nonlocal deep_mind_distill_thread
        was_active = deep_mind_engine.is_active
        snapshot = deep_mind_engine.end_session()
        affinity.revert_commitment("Deep_Mind")
        if hasattr(gui, "dismiss_deep_mind_card"):
            gui.dismiss_deep_mind_card()

        thawed_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
        thawed_tier = manual_persona_override or thawed_felt["final_tier"]
        avatar.display(thawed_tier)
        gui.update_telemetry(
            vader_score=0.0,
            current_tier=thawed_tier,
            neuro_data=neuro.chemicals,
            esteem_val=esteem.current_t_score,
            affinity_data=affinity.themes,
        )

        transcript_snapshot = (snapshot or {}).get("transcript", [])
        topic_snapshot = (snapshot or {}).get("session_topic", "")

        if was_active and transcript_snapshot:
            ai_curr_name = settings_manager.get("ai_name", "Calypso")
            comp_curr_name = memory.core_facts.get("companion_name", "Companion")
            gui.append_system_notice(
                f"{notice_prefix}: Emotion engine & TTS restored. Distilling session summary for {ai_curr_name} & starting Deep_Mind hyper-decay."
            )

            def _distill_and_index_deep_mind():
                summary_text = deep_mind_engine.summarize_session_for_calypso(
                    transcript=transcript_snapshot,
                    session_topic=topic_snapshot,
                    ai_name=ai_curr_name,
                    companion_name=comp_curr_name,
                )
                # 1. Bridge into prompt header for next 3 turns (with verbatim topic anchor)
                deep_mind_engine.set_handoff_summary(summary_text, session_topic=topic_snapshot)

                # 2. Index into Tier 2 ChromaDB long-term episodic memory
                memory.record_deep_mind_summary(
                    summary_text=summary_text,
                    session_topic=topic_snapshot,
                )

                # 3. Anchor as a strictly alternating user -> assistant pair in Tier 1 Working Session History
                # so Gemma 4's Jinja chat template never sees two consecutive `assistant` turns without a `user` turn.
                now_epoch = round(time.time(), 2)
                now_str = time.strftime("%Y-%m-%d %H:%M")
                topic_clause = f" on \"{topic_snapshot}\"" if topic_snapshot else ""
                conversation_history.append({
                    "role": "user",
                    "content": (
                        f"[System Event: Deep Mind analytical stasis session concluded{topic_clause}. "
                        f"Integrate what you and {comp_curr_name} just worked on into your active memory.]"
                    ),
                    "epoch": now_epoch,
                    "timestamp": now_str,
                })
                conversation_history.append({
                    "role": "assistant",
                    "content": summary_text,
                    "epoch": now_epoch,
                    "timestamp": now_str,
                })
                memory.save_working_session(conversation_history)
                gui.append_system_notice(f"🧠 [Deep Mind Memory Integrated]: {summary_text}")

            deep_mind_distill_thread = threading.Thread(target=_distill_and_index_deep_mind, daemon=True)
            deep_mind_distill_thread.start()
        else:
            gui.append_system_notice(
                f"{notice_prefix}: Deep_Mind refractory hyper-decay started. Emotion engine & TTS restored."
            )

    def _toggle_deep_mind_tools():
        new_state = deep_mind_engine.toggle_agent_tools()
        state_lbl = (
            "ENABLED (Python & OS Inspection + Direct File Write / Patch Tools)"
            if new_state
            else "DISABLED (Pure Code Review / Chat)"
        )
        gui.append_system_notice(f"🛠️ [Deep Mind Agent Tools]: {state_lbl}.")
        return new_state

    def _toggle_deep_mind_direct_write():
        new_val = deep_mind_engine.toggle_direct_write()
        deep_mind_agent.router.direct_write_enabled = new_val
        if new_val:
            gui.append_system_notice(
                "✍️ [Deep Mind Direct Write]: ENABLED (Direct file creation & editing with mandatory backups in workspace/backup/)."
            )
        else:
            gui.append_system_notice(
                "🛡️ [Deep Mind Write Mode]: APPROVAL CARDS ONLY (File writes staged as manual Action Deck proposal cards)."
            )
        return new_val

    def _undo_deep_mind_patch(prop: dict):
        u_ok, u_msg = deep_mind_agent.router.restore_workspace_backup(prop)
        if u_ok:
            gui.append_system_notice(f"↩️ [Workspace Backup Restored]: {u_msg}")
            deep_mind_engine.record_action_outcome(
                f"User clicked UNDO and rolled back '{prop.get('rel_path')}' via workspace/backup/."
            )
        else:
            gui.append_system_notice(f"⚠️ [Backup Restore Error]: {u_msg}")
        return u_ok, u_msg

    def _surface_deep_mind_patch_card(proposal: dict):
        def _approve_patch(prop: dict):
            ok, msg, bak_path = deep_mind_agent.router.apply_patch_proposal(prop)
            if ok:
                gui.append_system_notice(f"✓ [Deep Mind Patch Applied]: {msg}")
                deep_mind_engine.record_action_outcome(f"User APPROVED and applied patch to '{prop.get('rel_path')}'. {msg}")
            else:
                gui.append_system_notice(f"⚠️ [Deep Mind Patch Error]: {msg}")
                deep_mind_engine.record_action_outcome(f"Patch apply failed for '{prop.get('rel_path')}': {msg}")
            return ok, msg, bak_path

        def _reject_patch(prop: dict):
            rel_p = prop.get("rel_path", "file")
            gui.append_system_notice(f"✕ [Deep Mind Patch Declined]: Rejected proposed edit to '{rel_p}'.")
            deep_mind_engine.record_action_outcome(f"User REJECTED proposed patch for '{rel_p}'.")

        gui.append_deep_mind_patch_card(
            proposal=proposal,
            on_approve=_approve_patch,
            on_reject=_reject_patch,
            on_undo=_undo_deep_mind_patch,
            already_applied=False,
        )

    def _surface_deep_mind_written_receipt(receipt: dict):
        rel_p = receipt.get("rel_path", "file")
        is_new = bool(receipt.get("is_new_file", False))
        bak_p = receipt.get("backup_path")
        bak_note = f" (backup → workspace/backup/{Path(bak_p).name})" if bak_p else " (new file created)"
        action_verb = "Created" if is_new else "Updated"
        gui.append_system_notice(f"✍️ [Deep Mind File Written]: {action_verb} `{rel_p}`{bak_note}")
        gui.append_deep_mind_patch_card(
            proposal=receipt,
            on_undo=_undo_deep_mind_patch,
            already_applied=True,
        )

    def _surface_deep_mind_command_card(cmd_proposal: dict):
        def _approve_run_cmd(c_prop: dict):
            res = deep_mind_agent.router.execute_approved_os_command(c_prop)
            rc = res.get("returncode", -1)
            icon = "✓" if res.get("ok") else "⚠️"
            gui.append_system_notice(f"{icon} [Deep Mind Command Executed]: `$ {c_prop.get('command')}` (exit {rc})")
            deep_mind_engine.record_action_outcome(
                f"User APPROVED and executed command `{c_prop.get('command')}` -> exit code {rc}.\n"
                f"Console output:\n{res.get('output', '')[:1600]}"
            )
            return res

        def _reject_cmd(c_prop: dict):
            cmd_s = c_prop.get("command", "")
            gui.append_system_notice(f"✕ [Deep Mind Command Denied]: Declined `$ {cmd_s}`.")
            deep_mind_engine.record_action_outcome(f"User DENIED proposed command `{cmd_s}`.")

        def _send_cmd_output_to_gemma(c_prop: dict, res: dict):
            cmd_s = c_prop.get("command", "")
            rc = res.get("returncode", -1)
            out_s = res.get("output", "")[:5000]
            if not deep_mind_engine.is_active:
                _engage_deep_mind_session(topic_hint=f"Command diagnostics: {cmd_s}")
                _surface_deep_mind_card(0.75, start_active=True)
            # Clear pending_action_notes since we are sending the full command output directly in this prompt
            deep_mind_engine.consume_action_outcomes()
            follow_up = (
                f"Here is the output from running `{cmd_s}` (exit code {rc}). "
                f"Analyze these results and advise on the next step:\n```\n{out_s}\n```"
            )
            gui.append_user_message(follow_up)
            input_queue.put(follow_up)

        gui.append_deep_mind_command_card(
            cmd_proposal=cmd_proposal,
            on_approve_run=_approve_run_cmd,
            on_reject=_reject_cmd,
            on_send_output=_send_cmd_output_to_gemma,
        )

    deep_mind_agent.router.on_patch_proposed = _surface_deep_mind_patch_card
    deep_mind_agent.router.on_file_written = _surface_deep_mind_written_receipt
    deep_mind_agent.router.on_command_proposed = _surface_deep_mind_command_card

    def _surface_deep_mind_card(intensity_val: float, topic_hint: str = "", start_active: bool = False):
        gui.append_deep_mind_card(
            intensity=intensity_val,
            temperature=deep_mind_engine.temperature,
            start_active=start_active,
            tools_enabled=deep_mind_engine.agent_tools_enabled,
            direct_write_enabled=deep_mind_engine.direct_write_enabled,
            on_engage=lambda: _engage_deep_mind_session(topic_hint=topic_hint),
            on_decline=lambda: _conclude_deep_mind_session("🌿 [Deep Mind Grounded]"),
            on_export=_export_deep_mind_session,
            on_exit=lambda: _conclude_deep_mind_session("🌿 [Deep Mind Concluded]"),
            on_toggle_tools=_toggle_deep_mind_tools,
            on_toggle_direct_write=_toggle_deep_mind_direct_write,
        )

    def _start_harmony_listening_session():
        if not music_manager or not music_manager.is_configured():
            gui.append_system_notice(
                "🔒 [Harmony Shared Listening]: Please configure your Music Library folder in Audio → Select Music Library Folder..."
            )
            return
        current_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
        target_mood = (manual_persona_override or current_felt["final_tier"] or "eutierria").lower()
        music_manager.prepare_mood_session(target_mood)
        if music_manager.is_playing and music_manager.current_track:
            track_title = music_manager.format_track_display(music_manager.current_track)
            gui.append_system_notice(
                f"🎵 [Shared Listening Engaged]: 5-turn Harmony lock active — continuing '{track_title}'."
            )
        else:
            gui.append_system_notice(
                "🎵 [Shared Listening Engaged]: 5-turn Harmony lock active — Mini-Player ready (press ▶ Play or 📂 Open Music to start)."
            )

    def _stop_harmony_listening_session(notice_text: str = "🌿 [Harmony Concluded]: Shared listening stopped — refractory hyper-decay engaged."):
        if affinity and hasattr(affinity, "revert_commitment"):
            affinity.revert_commitment("Harmony")
        if music_manager:
            music_manager.stop(stop_visualizer=True)
        if hasattr(gui, "dismiss_harmony_card"):
            gui.dismiss_harmony_card()
        if notice_text:
            gui.append_system_notice(notice_text)

    # RESTORE PENDING ACTION DECK PROPOSALS (SURGE / RENEWAL)
    # -------------------------------------------------------------
    if affinity.pending_commitment_candidate:
        cand = affinity.pending_commitment_candidate
        c_theme = cand["theme"]
        c_label = cand["label"]
        c_intensity = cand.get("intensity", 0.70)

        if c_theme == "Harmony" and (not music_manager or not music_manager.is_configured()):
            affinity.pending_commitment_candidate = None
            affinity.offered_themes.discard("Harmony")
            affinity.save_state()
        elif c_theme == "Wonder":
            _surface_wonder_conclave_card(c_intensity)
            gui.append_system_notice(f"⚡ [Action Deck Restored]: Pending surge proposal for '{c_theme}' surfaced.")
        elif c_theme == "Deep_Mind":
            _surface_deep_mind_card(c_intensity, start_active=False)
            gui.append_system_notice(f"⚡ [Action Deck Restored]: Pending surge proposal for '{c_theme}' surfaced.")
        elif c_theme == "Arousal":
            _surface_sensation_persona_card(c_intensity, label_val=c_label)
            gui.append_system_notice(f"⚡ [Action Deck Restored]: Pending surge proposal for '{c_theme}' surfaced.")
        else:
            def _reboot_accept_commitment(th=c_theme):
                affinity.commit_to_affinity(th, duration=5)
                if th == "Harmony":
                    _start_harmony_listening_session()
                else:
                    gui.append_system_notice(f"🌟 [Immersion Engaged]: 5-turn lock active for {th}.")

            def _reboot_decline_commitment(th=c_theme):
                affinity.revert_commitment(th)
                if th == "Harmony":
                    _stop_harmony_listening_session(f"🌿 [Immersion Grounded]: {th} refractory hyper-decay started.")
                else:
                    gui.append_system_notice(f"🌿 [Immersion Grounded]: {th} refractory hyper-decay started.")

            gui.append_affinity_commitment_card(
                theme_name=c_theme,
                label=c_label,
                intensity=c_intensity,
                on_accept=_reboot_accept_commitment,
                on_decline=_reboot_decline_commitment
            )
            gui.append_system_notice(f"⚡ [Action Deck Restored]: Pending surge proposal for '{c_theme}' surfaced.")

    if deep_mind_engine.is_active:
        avatar.display("gemma")
        _surface_deep_mind_card(
            max(0.75, affinity.themes.get("Deep_Mind", {}).get("intensity", 0.75)),
            start_active=True,
        )
        gui.append_system_notice("🧠 [Action Deck Restored]: Active Deep Mind analytical stasis session resumed.")

    if affinity.pending_renewal_candidate:
        ren = affinity.pending_renewal_candidate
        r_theme = ren["theme"]
        r_label = ren["label"]

        def _reboot_extend_study():
            affinity.extend_commitment(5)
            if r_theme == "Wonder" and conclave_engine.is_active:
                conclave_engine.turns_remaining = 5
                conclave_engine.save_state()
            gui.append_system_notice(f"⏳ [Immersion Extended]: 5 more turns locked for {r_theme}.")

        def _reboot_revert_study():
            if r_theme == "Wonder" and conclave_engine.is_active:
                _conclude_conclave_session("🏛️ [Conclave Concluded]")
            elif r_theme == "Harmony":
                affinity.revert_commitment(r_theme)
                _stop_harmony_listening_session("🌿 [Harmony Concluded]: Reverted to baseline homeostasis.")
            else:
                affinity.revert_commitment(r_theme)
                gui.append_system_notice(f"🌿 [Immersion Concluded]: Reverted to baseline homeostasis.")

        gui.append_affinity_renewal_card(
            theme_name=r_theme,
            label=r_label,
            on_extend=_reboot_extend_study,
            on_revert=_reboot_revert_study
        )
        gui.append_system_notice(f"⏳ [Action Deck Restored]: Pending cycle renewal for '{r_theme}' surfaced.")

    if affinity.pending_modest_proposal and affinity.pending_modest_proposal.get("essay_text"):
        saved_prop = affinity.pending_modest_proposal

        def _reboot_diffuse_abyss():
            affinity.clear_pending_modest_proposal()
            affinity.revert_commitment("Abyss")
            affinity.trigger_hyper_decay("Abyss", "Annoyance", "Conformity", immediate_drain_ratio=0.75)
            affinity.add_charge("Humor", 0.35)
            affinity.add_charge("Sarcasm", 0.20)
            with neuro.lock:
                neuro.chemicals['endorphins'] = min(1.0, neuro.chemicals.get('endorphins', 0.2) + 0.25)
                neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals.get('dopamine', 0.4) + 0.20)
                neuro.chemicals['norepinephrine'] = max(0.05, neuro.chemicals.get('norepinephrine', 0.2) - 0.25)
                neuro.calculate_valence()
                neuro.save_state()
            gui.append_system_notice("🏳️ [Bureaucratic Amnesty]: Satirical treatise acknowledged. Tension diffused into humor.")

        def _reboot_dismiss_proposal():
            affinity.clear_pending_modest_proposal()

        gui.append_modest_proposal_card(
            proposal_data=saved_prop,
            on_diffuse=_reboot_diffuse_abyss,
            on_dismiss=_reboot_dismiss_proposal
        )
        gui.append_system_notice("⚖️ [Action Deck Restored]: Pending 'A Modest Proposal' treatise surfaced.")

    if memory.core_facts.get("pending_mind_key_card", False) and memory.core_facts.get("mind_key"):
        gui.append_mind_key_card(
            key_phrase=memory.core_facts["mind_key"],
            on_dismiss=_on_mind_key_card_dismissed
        )
        gui.append_system_notice("🗝️ [Action Deck Restored]: Pending Sanctuary Mind Key surfaced.")
    # Shared cognitive state variables across cycles and idle ticks
    manual_persona_override = None
    turns_since_digestion = 5
    dynamic_idle_delay = random.randint(240, 480)
    active_reverie_mode = "baseline"
    active_ambiguity_context = ""
    study_turns_remaining = 0
    is_study_session_active = False
    active_study_theme = "Study Session"
    inquiry_card_active = False 
    last_interaction_time = time.time()
    last_reverie_check_time = time.time()
    short_reverie_card_active = False
    is_cycle_active = False
    pending_curiosity_proposal = None
    pending_goal_checkin = None
    active_persistent_goal_card = None

    def _build_default_goal_ack_note(goal_id: str) -> str:
        g_obj = goal_manager.get_goal(goal_id)
        if g_obj and (g_obj.get("is_financial_goal") or g_obj.get("financial_target_amount")):
            return budget_manager.build_audit_goal_progress_note()
        return f"Check-in engaged and acknowledged with {settings_manager.get('ai_name', 'Calypso')}."

    def _surface_goal_finale(goal_obj: dict, trigger_chat: bool = True):
        """
        Surfaces the 100% Goal Finale GUI card in the Action Deck and optionally
        initiates Calypso's 100% final check-in conversation.
        """
        if not goal_obj:
            return
        g_id = goal_obj.get("id", "")
        g_title = goal_obj.get("title", "Personal Goal")

        def _on_goal_achieved():
            ok, msg, _ = goal_manager.complete_goal(g_id, final_note="Goal achieved at 100% final check-in!")
            gui.refresh_calendar_window()
            gui.refresh_budget_window()
            if ok:
                with neuro.lock:
                    neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals.get('dopamine', 0.5) + 0.30)
                    neuro.chemicals['serotonin'] = min(1.0, neuro.chemicals.get('serotonin', 0.5) + 0.25)
                    neuro.chemicals['oxytocin'] = min(1.0, neuro.chemicals.get('oxytocin', 0.5) + 0.25)
                    neuro.calculate_valence()
                    neuro.save_state()
                esteem.current_t_score = min(80.0, esteem.current_t_score + 4.0)
                affinity.add_charge("Harmony", 0.30)
                affinity.add_charge("Romance", 0.20)
                gui.append_system_notice(f"🏆 [Goal Achieved]: '{g_title}' completed! Limbic pride & warmth elevated.")
                input_queue.put(
                    f"[System Event: Your companion just marked their personal goal \"{g_title}\" as ACHIEVED on the 100% Goal Finale card! "
                    f"Celebrate this victory with genuine pride, warmth, and excitement as their partner!]"
                )

        def _on_goal_extend():
            ok, msg, updated_g = goal_manager.extend_goal_deadline(g_id, extra_days=7)
            gui.refresh_calendar_window()
            gui.refresh_budget_window()
            if ok and updated_g:
                new_d = updated_g.get("target_date", "")
                gui.append_system_notice(f"⏳ [Goal Extended]: '{g_title}' deadline pushed +7 days to {new_d}.")
                input_queue.put(
                    f"[System Event: Your companion extended the deadline for their goal \"{g_title}\" by 7 days (new target: {new_d}). "
                    f"Acknowledge the extension supportively, keep them focused, and push them to finish strong in this final sprint!]"
                )

        def _on_goal_discuss():
            # Snooze the 100% card for 4 hours while replanning so it doesn't immediately re-insert or vanish forever
            goal_manager.snooze_checkpoint(g_id, 100, minutes=240)
            curr_ai_lbl = settings_manager.get("ai_name", "Calypso")
            input_queue.put(
                f"[System Event: Your companion clicked 'Re-plan with {curr_ai_lbl}' on the 100% Goal Finale card for \"{g_title}\". "
                f"Ask what got in the way or how close they are, and help them adjust their game plan like a supportive, focused partner.]"
            )

        def _on_goal_snooze():
            goal_manager.snooze_checkpoint(g_id, 100, minutes=720)
            gui.append_system_notice(f"⏳ [100% Goal Check-in Snoozed]: '{g_title}' finale card snoozed for 12 hours.")

        gui.append_goal_finale_card(
            goal=goal_obj,
            on_achieved=_on_goal_achieved,
            on_extend=_on_goal_extend,
            on_discuss=_on_goal_discuss,
            on_snooze=_on_goal_snooze
        )
        gui.append_system_notice(f"🏁 [100% Goal Check-in]: '{g_title}' has reached its deadline! Finale card surfaced on Action Deck.")
        if trigger_chat:
            goal_manager.mark_checkpoint_engaged(g_id, 100)
            input_queue.put(goal_manager.build_finale_checkin_prompt(goal_obj))

    def _apply_life_quest_limbic_boost():
        """Applies a warm neurochemical and affinity lift when a real-world quest is completed."""
        with neuro.lock:
            neuro.chemicals["dopamine"] = min(1.0, neuro.chemicals.get("dopamine", 0.5) + 0.25)
            neuro.chemicals["oxytocin"] = min(1.0, neuro.chemicals.get("oxytocin", 0.5) + 0.22)
            neuro.chemicals["endorphins"] = min(1.0, neuro.chemicals.get("endorphins", 0.3) + 0.18)
            neuro.chemicals["serotonin"] = min(1.0, neuro.chemicals.get("serotonin", 0.5) + 0.15)
            neuro.calculate_valence()
            neuro.save_state()
        esteem.current_t_score = min(80.0, esteem.current_t_score + 2.5)
        affinity.add_charge("Harmony", 0.22)
        affinity.add_charge("Wonder", 0.15)

    def _archive_quest_photo_to_scrapbook(src_path: Path, quest_title: str, vision_desc: str) -> Path | None:
        """
        Copies a user's uploaded quest photo into `IMAGES_OUTPUT_DIR` (leaving their original file
        untouched) and registers metadata in `gallery_history.json` under 'Shared Moments'.
        """
        try:
            config.IMAGES_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            ext = src_path.suffix.lower()
            if media_processor and ext in media_processor.camera_raw_extensions:
                converted = media_processor.convert_raw_to_rgb(src_path)
                if not converted or not converted.exists():
                    return None
                dest_candidate = config.IMAGES_OUTPUT_DIR / f"quest_{int(time.time())}_{src_path.stem}.jpg"
                dest_path = media_processor._get_unique_path(dest_candidate)
                shutil.move(str(converted), str(dest_path))
            else:
                dest_candidate = config.IMAGES_OUTPUT_DIR / f"quest_{int(time.time())}_{src_path.name}"
                dest_path = media_processor._get_unique_path(dest_candidate) if media_processor else dest_candidate
                shutil.copy2(str(src_path), str(dest_path))

            gallery_file = memory.memory_dir / "gallery_history.json"
            history_list = []
            if gallery_file.exists():
                try:
                    with open(gallery_file, "r", encoding="utf-8") as f:
                        loaded_gal = json.load(f)
                        if isinstance(loaded_gal, list):
                            history_list = loaded_gal
                except Exception:
                    history_list = []

            now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
            history_list.append(
                {
                    "file_name": dest_path.name,
                    "file_path": str(dest_path),
                    "timestamp": now_str,
                    "prompt": f"Real-World Quest: {quest_title}",
                    "metadata": {
                        "origin": "life_quest",
                        "tier": "Adventure",
                        "scrapbook_title": f"🧭 {quest_title}",
                        "scrapbook_caption": vision_desc,
                    },
                }
            )
            tmp_gal = gallery_file.with_suffix(".tmp")
            with open(tmp_gal, "w", encoding="utf-8") as f:
                json.dump(history_list, f, indent=2)
            os.replace(tmp_gal, gallery_file)
            return dest_path
        except Exception as e:
            logger.warning(f"[LifeQuests] Could not archive quest photo to scrapbook: {e}")
            return None

    def _surface_life_quest_card(quest_obj: dict):
        """Pins the persistent Real-World Life Quest card onto the Action Deck."""
        if not quest_obj:
            return
        q_title = str(quest_obj.get("title") or "Real-World Adventure")

        def _on_quest_upload_photo(photo_path: Path):
            def _photo_worker():
                if not photo_path or not photo_path.exists():
                    gui.set_life_quest_card_listening(False, "⚠️ File not found — please choose another photo.")
                    return

                description = ""
                if media_processor:
                    with gpu_vram_lock:
                        description = media_processor.run_analysis(photo_path, mode="describe")

                if not description or description.startswith("Error:") or description.startswith("[Notice: Vision analysis failed"):
                    description = f"A photo shared from the real-world adventure '{q_title}' ({photo_path.name})."

                archived = _archive_quest_photo_to_scrapbook(photo_path, q_title, description)

                from modules.games.bankroll_manager import get_card_bankroll_manager
                bankroll_mgr = get_card_bankroll_manager()
                receipt = life_quest_engine.complete_active_quest(
                    method="photo",
                    summary=description,
                    photo_path=str(archived or photo_path),
                    bankroll_manager=bankroll_mgr,
                )
                if not receipt:
                    return

                _apply_life_quest_limbic_boost()
                awarded = receipt["chips_awarded"]
                gui.complete_life_quest_card_animation(f"🏆 Photo Shared! +{awarded:,} Chips Awarded!")
                gui.root.after(
                    0,
                    lambda: gui.append_system_notice(
                        f"🪙 [Quest Complete — +{awarded:,} Chips]: {receipt['reward_message']}"
                    ),
                )
                input_queue.put(
                    f"[System Event: Your companion just completed the real-world adventure \"{q_title}\" and uploaded "
                    f"a photo ('{photo_path.name}') to share the experience with you! "
                    f"Visual details of their photo:\n\"{description}\"\n"
                    f"React warmly, enthusiastically, and observantly to the specific details in their photo and celebrate "
                    f"that they went out and experienced it. Never mention chip counts, cards, or UI buttons.]"
                )

            threading.Thread(target=_photo_worker, daemon=True).start()

        def _on_quest_discuss():
            curr_ai = settings_manager.get("ai_name", "Calypso")
            discuss_prompt = life_quest_engine.begin_adventure_discussion(ai_name=curr_ai)
            if discuss_prompt:
                input_queue.put(discuss_prompt)

        def _on_quest_decline():
            declined = life_quest_engine.decline_active_quest()
            if declined:
                gui.append_system_notice(
                    f"🌿 [Real-World Quest Declined]: '{declined.get('title', q_title)}' cleared from Action Deck."
                )

        gui.append_life_quest_card(
            quest=quest_obj,
            on_upload_photo=_on_quest_upload_photo,
            on_discuss=_on_quest_discuss,
            on_decline=_on_quest_decline,
        )

    # Restore any persistent active Life Quest card from previous session onto the Action Deck
    if life_quest_engine.has_active_quest():
        restored_q = life_quest_engine.get_active_quest()
        if restored_q:
            _surface_life_quest_card(restored_q)
            gui.append_system_notice(
                f"🧭 [Action Deck Restored]: Active real-world quest '{restored_q.get('title')}' surfaced."
            )

    def engage_study_session(theme: str = "Research Discussion"):
        nonlocal study_turns_remaining, is_study_session_active, manual_persona_override, active_study_theme
        active_study_theme = theme
        manual_persona_override = "thoughtful"
        study_turns_remaining = 5
        is_study_session_active = True
        avatar.display("thoughtful")
        with neuro.lock:
            neuro.chemicals['acetylcholine'] = min(1.0, neuro.chemicals.get('acetylcholine', 0.5) + 0.30)
            neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals.get('dopamine', 0.5) + 0.20)
            neuro.chemicals['norepinephrine'] = min(1.0, neuro.chemicals.get('norepinephrine', 0.3) + 0.10)
            neuro.calculate_valence()
            neuro.save_state()
        gui.append_system_notice(f"📖 [{theme} Engaged]: 5-turn Thoughtful persona lock active.")

    def process_research_queue_item(item_id: str, on_complete=None):
        """
        Executes a single queued Web Research / Scraper / Recipe item (`item_id`),
        updating neurochemistry, Cookbook Recipe Vault (if Recipe), or surfacing an
        Epistemic Research Dossier Card on the Action Deck (if General Research).
        """
        item = web_research.get_queue_item(item_id)
        if not item:
            if callable(on_complete):
                on_complete({"success": False, "error": "Item not found"})
            return

        target_name = item.get("target", "Queued Target")
        ai_n = settings_manager.get("ai_name", "Calypso")
        gui.root.after(0, lambda: gui.append_system_notice(
            f"🌐 [Research Queue]: {ai_n} is scraping & analyzing '{target_name}'..."
        ))
        gui.refresh_research_queue_window()

        with neuro.lock:
            neuro.chemicals['acetylcholine'] = min(1.0, neuro.chemicals.get('acetylcholine', 0.5) + 0.25)
            neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals.get('dopamine', 0.5) + 0.15)
            neuro.calculate_valence()
            neuro.save_state()
        affinity.add_charge("Curiosity", 0.25)
        avatar.display("thoughtful")

        res = web_research.execute_queue_item(
            item_id=item_id,
            nutrition_manager=nutrition_manager,
            library_engine=library_engine
        )
        gui.refresh_research_queue_window()

        if not res.get("success"):
            err = res.get("error", "Unknown error")
            gui.root.after(0, lambda: gui.append_system_notice(f"⚠️ [Research Queue]: {err}"))
            if callable(on_complete):
                on_complete(res)
            return

        with neuro.lock:
            neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals.get('dopamine', 0.5) + 0.25)
            neuro.chemicals['serotonin'] = min(1.0, neuro.chemicals.get('serotonin', 0.5) + 0.20)
            neuro.calculate_valence()
            neuro.save_state()
        esteem.current_t_score = min(80.0, esteem.current_t_score + 2.5)

        if res.get("mode") == "recipe":
            rec = res.get("recipe_data", {})
            gui.refresh_nutrition_window()
            gui.root.after(0, lambda: gui.append_system_notice(
                f"🥗 [Recipe Extracted -> Cookbook Vault]: '{rec.get('title', target_name)}' "
                f"({rec.get('calories', 0)} kcal | {rec.get('protein_g', 0)}g P / {rec.get('carbs_g', 0)}g C / {rec.get('fat_g', 0)}g F) "
                f"saved to Recipe Vault & Aldi Price Pantry!"
            ))
        else:
            synthesis = res.get("synthesis", {})
            q_topic = synthesis.get("topic", target_name)
            conf = synthesis.get("confidence_score", 0.75)
            distilled_thought = (
                curiosity_engine.distill_research_thought(synthesis, fallback_topic=q_topic)
                if curiosity_engine else ""
            )
            if curiosity_engine:
                curiosity_engine.record_searched_topic(q_topic, outcome="searched")

            def _discuss_cb():
                if library_engine:
                    library_engine.index_research_entry(
                        topic=q_topic,
                        vetted_text=synthesis.get("vetted_consensus", ""),
                        sources=synthesis.get("sources", [])
                    )
                    gui.append_system_notice(f"📚 [Library]: Vetted findings for '{q_topic}' indexed into ChromaDB.")
                if conf >= 0.70 and curiosity_engine:
                    curiosity_engine.seed_companion_interest(
                        topic=q_topic,
                        domain="research",
                        inspiration_source="Web Research Queue",
                        initial_thought=distilled_thought,
                        shared_with_user=True,
                    )
                engage_study_session("Web Research")
                v_text = synthesis.get("vetted_consensus", "")
                input_queue.put(
                    f"[System Notice: You just completed queued online research regarding '{q_topic}'. "
                    f"Here is your audited consensus synthesis:\n{v_text}\n\n"
                    f"Share these key findings with your companion in your signature perceptive, thoughtful voice.]"
                )

            def _save_cb():
                if library_engine:
                    library_engine.index_research_entry(
                        topic=q_topic,
                        vetted_text=synthesis.get("vetted_consensus", ""),
                        sources=synthesis.get("sources", [])
                    )
                    gui.append_system_notice(f"📚 [Library]: Vetted findings for '{q_topic}' indexed into ChromaDB.")
                if conf >= 0.70 and curiosity_engine:
                    curiosity_engine.seed_companion_interest(
                        topic=q_topic,
                        domain="research",
                        inspiration_source="Web Research Queue",
                        initial_thought=distilled_thought,
                        shared_with_user=False,
                    )

            def _reject_cb():
                if library_engine:
                    library_engine.delete_research_entry(q_topic)
                if curiosity_engine:
                    curiosity_engine.record_proposal_feedback(q_topic, outcome="rejected", cooldown_days=28)
                gui.append_system_notice(f"✕ [Research Discarded]: '{q_topic}' rejected.")

            gui.root.after(0, lambda: gui.append_research_proposal_card(
                research_data=synthesis,
                on_discuss=_discuss_cb,
                on_save_library=_save_cb,
                on_reject=_reject_cb
            ))
            gui.root.after(0, lambda: gui.append_system_notice(
                f"✓ [Queue Research Complete]: '{q_topic}' ({int(conf * 100)}% consensus). Dossier surfaced on Action Deck."
            ))

        if callable(on_complete):
            on_complete(res)

    gui.on_process_research_queue_item = process_research_queue_item
    
    def run_emotion_cycle(stimulus_text: str, is_init: bool = False):
        nonlocal conversation_history, manual_persona_override, turns_since_digestion, dynamic_idle_delay
        nonlocal active_reverie_mode, active_ambiguity_context, study_turns_remaining, is_study_session_active, active_study_theme
        nonlocal inquiry_card_active, pending_curiosity_proposal, pending_goal_checkin, active_persistent_goal_card
        nonlocal last_reverie_check_time, short_reverie_card_active
        turns_since_digestion += 1

        # Intercept legacy or queued email notices so they never appear in GUI chat
        if stimulus_text.startswith("[Incoming Email Received]"):
            logger.info("[Core] Intercepted incoming email notice in input queue; routing to CheckEmailTask.")
            current_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
            active_tier = manual_persona_override or current_felt["final_tier"]
            ctx = AgencyContext(
                neuro=neuro,
                esteem=esteem,
                affinity=affinity,
                memory=memory,
                scenario_engine=scenario_engine,
                email_service=email_service,
                gui=gui,
                avatar=avatar,
                input_queue=input_queue,
                homeostasis=homeostasis,
                idle_duration=time.time() - last_interaction_time,
                current_tier=active_tier,
                conversation_history=conversation_history,
                personas=personas,
                kg_engine=kg_engine,
                media_processor=media_processor,
                image_gen=image_gen,
                music_gen=music_gen,
                web_research=web_research,
                library_engine=library_engine,
                coding_engine=coding_engine,
                curiosity_engine=curiosity_engine,
                on_engage_study_session=engage_study_session
            )
            CheckEmailTask().execute(ctx)
            return

        raw_user_input = stimulus_text
        ai_name = settings_manager.get("ai_name", "Calypso")

        is_scenario_start = stimulus_text.startswith("[SCENARIO_START:")
        user_lower = stimulus_text.lower()
        if any(kw in user_lower for kw in ["create a scenario", "create a roleplay scenario", "new scenario of us", "make a roleplay scenario", "write a scenario"]):
            concept = re.sub(
                r'^(?:' + re.escape(ai_name.lower()) + r',?\s*)?(can you\s*)?(please\s*)?(create|make|start|write)\s+(a\s+)?(roleplay\s+)?scenario\s+(of us\s+)?(about|where|in)?\s*',
                '', stimulus_text, flags=re.IGNORECASE
            ).strip()
            if concept and not stimulus_text.startswith("["):
                stimulus_text = f"[CREATE_SCENARIO: {concept}] {stimulus_text}"

        # 1. DEVELOPER SLASH COMMAND INTERCEPTOR
        if stimulus_text.startswith("/tokenizer") or stimulus_text.startswith("/tokens"):
            gui.open_tokenizer_window()
            gui.append_system_notice("🧮 [System]: Opened Context Window Tokenizer & Prompt Anatomy Analyzer.")
            return

        if stimulus_text.startswith("/debug"):
            gui.open_debugger(diagnostics, neuro=neuro, esteem=esteem, affinity=affinity)
            return

        if stimulus_text.startswith("/dump"):
            dump_file = diagnostics.create_blackbox_dump(
                neuro=neuro,
                esteem=esteem,
                affinity=affinity,
                scenario_engine=scenario_engine,
                history=conversation_history
            )
            gui.append_system_notice(f"📋 [Debug]: Diagnostic blackbox written to '{dump_file.name}'.")
            return
                
        if stimulus_text.startswith("/reverie"):
            rev_parts = stimulus_text.strip().split()
            if len(rev_parts) > 1 and rev_parts[1].lower() == "status":
                st = macro_reverie.get_status()
                pend_str = f" • Pending: '{st['pending_archetype']}'" if st["pending_archetype"] else " • Pending: None"
                gui.append_system_notice(
                    f"🌿 [Macro Reverie]: {st['rounds_recorded']}/{st['cycle_length']} turns recorded "
                    f"(Completed cycles: {st['completed_cycles']}){pend_str}"
                )
                return

            macro_reverie.force_queue_reverie(neuro, esteem, affinity)
            macro_payload = macro_reverie.get_pending_reverie(ai_name=ai_name)
            if macro_payload:
                macro_arch = macro_payload.get("archetype", "grounded_equilibrium")
                short_reverie_card_active = True
                last_reverie_check_time = time.time()

                def _on_accept_forced_macro(p=macro_payload["reverie_prompt"], arch=macro_arch):
                    nonlocal short_reverie_card_active
                    short_reverie_card_active = False
                    macro_reverie.clear_pending_reverie()
                    macro_reverie.apply_acceptance_somatic_shift(arch, neuro, affinity)
                    shift_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
                    gui.update_telemetry(
                        vader_score=0.0,
                        current_tier=manual_persona_override or shift_felt["final_tier"],
                        neuro_data=neuro.chemicals,
                        esteem_val=esteem.current_t_score,
                        affinity_data=affinity.themes
                    )
                    input_queue.put(p)

                def _on_ignore_forced_macro():
                    nonlocal last_reverie_check_time, short_reverie_card_active
                    macro_reverie.clear_pending_reverie()
                    last_reverie_check_time = time.time()
                    short_reverie_card_active = False

                gui.append_reverie_proposal_card(
                    note_text=macro_payload["note_text"],
                    on_accept=_on_accept_forced_macro,
                    on_ignore=_on_ignore_forced_macro,
                    header_text="🌿 DEEP REVERIE // HEART-TO-HEART",
                    accept_text="Check In 💬"
                )
            return

        if stimulus_text.startswith("/quest"):
            q_parts = stimulus_text.strip().split()
            sub_cmd = q_parts[1].lower() if len(q_parts) > 1 else ""
            if sub_cmd == "status":
                st = life_quest_engine.get_status()
                act_s = f" • Active: '{st['active_quest_title']}'" if st["active_quest_title"] else ""
                pend_s = f" • Pending Reverie: '{st['pending_reverie_title']}'" if st["pending_reverie_title"] else ""
                gui.append_system_notice(
                    f"🧭 [Life Quests]: {st['rounds_since_last_quest']}/{st['cycle_length']} rounds "
                    f"(Catalog: {st['catalog_count']} • Completed: {st['completed_count']} • Reward: +{st['reward_chips']} chips)"
                    f"{act_s}{pend_s}"
                )
                return

            if life_quest_engine.has_active_quest():
                active_q = life_quest_engine.get_active_quest()
                _surface_life_quest_card(active_q)
                gui.append_system_notice(
                    f"🧭 [Life Quests]: Active quest '{active_q.get('title')}' is already pinned on the Action Deck."
                )
                return

            life_quest_engine.force_queue_quest_reverie(curiosity_engine=curiosity_engine, use_llm=False)
            q_payload = life_quest_engine.get_pending_reverie(ai_name=ai_name)
            if q_payload:
                short_reverie_card_active = True
                last_reverie_check_time = time.time()

                def _on_accept_forced_quest(p=q_payload["reverie_prompt"]):
                    nonlocal short_reverie_card_active
                    short_reverie_card_active = False
                    accepted_q = life_quest_engine.accept_reverie_into_active_quest()
                    if accepted_q:
                        _surface_life_quest_card(accepted_q)
                        affinity.add_charge("Curiosity", 0.14)
                        affinity.add_charge("Harmony", 0.10)
                    input_queue.put(p)

                def _on_ignore_forced_quest():
                    nonlocal last_reverie_check_time, short_reverie_card_active
                    life_quest_engine.ignore_pending_reverie(cooldown_rounds=25)
                    last_reverie_check_time = time.time()
                    short_reverie_card_active = False

                gui.append_reverie_proposal_card(
                    note_text=q_payload["note_text"],
                    on_accept=_on_accept_forced_quest,
                    on_ignore=_on_ignore_forced_quest,
                    header_text="🧭 IDLE REVERIE // REAL-WORLD SPARK",
                    accept_text="Hear Idea 💬",
                    secondary_text="Maybe Later ✕",
                )
            return
                                
        if stimulus_text.startswith("/scan"):
            parts = stimulus_text.strip().split()
            target = parts[1].lower() if len(parts) > 1 else "all"

            if target in ["doc", "docs", "documents", "all"]:
                gui._trigger_batch_docs()
            if target in ["media", "images", "photos", "all"]:
                gui._trigger_batch_images()
            return

        if stimulus_text.startswith("/persona") or stimulus_text.startswith("/state"):
            parts = stimulus_text.strip().split()
            if len(parts) > 1:
                target_state = parts[1].lower()
                if target_state in ["reset", "auto", "clear"]:
                    manual_persona_override = None
                    if deep_mind_engine.is_active:
                        _conclude_deep_mind_session("🌿 [Deep Mind Concluded]")
                    else:
                        gui.append_system_notice("⚙️ [System: Manual persona override CLEARED. Dynamic homeostasis resumed.]")
                else:
                    manual_persona_override = target_state
                    avatar.display(target_state)
                    gui.append_system_notice(f"⚙️ [System: Manual persona LOCKED to '{target_state.upper()}'.]")
            else:
                gui.append_system_notice(f"⚙️ [Current Override: {manual_persona_override or 'None (Auto)'}]")
            return

        if stimulus_text.startswith("/alarm"):
            parts = stimulus_text.strip().split(maxsplit=1)
            if len(parts) > 1:
                arg = parts[1].strip()
                if arg in ["off", "clear", "cancel", "disable"]:
                    msg = alarm_service.clear_alarm()
                    gui.append_system_notice(f"⏰ [Alarm]: {msg}")
                elif arg in ["status", "check"]:
                    gui.append_system_notice(f"⏰ [Alarm]: {alarm_service.get_status_prompt()}")
                else:
                    success, msg = alarm_service.set_alarm(arg)
                    gui.append_system_notice(f"⏰ [Alarm]: {msg}")
            else:
                gui.append_system_notice(f"⏰ [Alarm]: {alarm_service.get_status_prompt()} (Usage: /alarm 7:30am | /alarm off)")
            return

        if stimulus_text.startswith("/calendar") or stimulus_text.startswith("/dates"):
            parts = stimulus_text.strip().split(maxsplit=1)
            if len(parts) > 1:
                arg = parts[1].strip()
                if arg.lower().startswith("add "):
                    payload = arg[4:].strip()
                    ok, msg, _ = temporal_engine.parse_and_add_tag(payload)
                    gui.append_system_notice(f"📅 [Calendar]: {msg}")
                elif arg.lower().startswith("del ") or arg.lower().startswith("remove "):
                    target_q = arg.split(maxsplit=1)[1].strip()
                    ok, msg = temporal_engine.remove_entry(target_q)
                    gui.append_system_notice(f"📅 [Calendar]: {msg}")
                else:
                    gui.append_system_notice(temporal_engine.format_ledger_summary())
            else:
                gui.append_system_notice(temporal_engine.format_ledger_summary())
            return

        if stimulus_text.startswith("/goal") or stimulus_text.startswith("/goals"):
            parts = stimulus_text.strip().split(maxsplit=1)
            if len(parts) > 1:
                arg = parts[1].strip()
                arg_l = arg.lower()
                if arg_l.startswith("add "):
                    payload = arg[4:].strip()
                    ok, msg, new_g = goal_manager.parse_and_add_tag(payload, source="chat")
                    gui.refresh_calendar_window()
                    gui.append_system_notice(f"🎯 [Goals]: {msg}")
                    if ok and new_g:
                        input_queue.put(f"[GOAL_CREATED_IN_CALENDAR:{new_g['id']}]")
                elif arg_l.startswith("progress ") or arg_l.startswith("update "):
                    payload = arg.split(maxsplit=1)[1].strip()
                    ok, msg, _ = goal_manager.record_progress_tag(payload)
                    gui.refresh_calendar_window()
                    gui.append_system_notice(f"🎯 [Goals]: {msg}")
                elif arg_l.startswith("done ") or arg_l.startswith("complete "):
                    target_q = arg.split(maxsplit=1)[1].strip()
                    ok, msg, done_g = goal_manager.complete_goal(target_q)
                    gui.refresh_calendar_window()
                    gui.append_system_notice(f"🏆 [Goals]: {msg}")
                elif arg_l.startswith("del ") or arg_l.startswith("remove "):
                    target_q = arg.split(maxsplit=1)[1].strip()
                    ok, msg = goal_manager.remove_goal(target_q)
                    gui.refresh_calendar_window()
                    gui.append_system_notice(f"🎯 [Goals]: {msg}")
                elif arg_l.startswith("checkin"):
                    sub = arg.split()[1:]
                    pct_val = 25
                    goal_q = ""
                    for token in sub:
                        clean_tok = token.rstrip("%")
                        if clean_tok in ("25", "50", "75", "100"):
                            pct_val = int(clean_tok)
                        else:
                            goal_q = token
                    pair = goal_manager.force_trigger_checkpoint(goal_q, pct_val)
                    if not pair:
                        gui.append_system_notice("⚠️ [Goals]: No active goal found to trigger check-in.")
                    else:
                        g_obj, cp_obj = pair
                        if pct_val == 100:
                            goal_manager.mark_checkpoint_surfaced(g_obj["id"], 100)
                            _surface_goal_finale(g_obj, trigger_chat=True)
                        else:
                            goal_manager.mark_checkpoint_surfaced(g_obj["id"], pct_val)
                            active_persistent_goal_card = (g_obj["id"], pct_val)
                            payload = goal_manager.build_reverie_checkin_payload(g_obj, cp_obj, ai_name=ai_name)

                            def _accept_forced(p=payload["reverie_prompt"], gid=g_obj["id"], p_pct=pct_val):
                                nonlocal pending_goal_checkin, active_persistent_goal_card
                                active_persistent_goal_card = None
                                goal_manager.mark_checkpoint_engaged(gid, p_pct)
                                pending_goal_checkin = {"goal_id": gid, "pct": p_pct, "awaiting_ack": True}
                                input_queue.put(p)

                            def _complete_forced(gid=g_obj["id"], p_pct=pct_val):
                                nonlocal pending_goal_checkin, active_persistent_goal_card
                                active_persistent_goal_card = None
                                note = _build_default_goal_ack_note(gid)
                                ok_c, _, _ = goal_manager.record_progress(gid, note, checkpoint_pct=p_pct)
                                if pending_goal_checkin and pending_goal_checkin.get("goal_id") == gid and pending_goal_checkin.get("pct") == p_pct:
                                    pending_goal_checkin = None
                                if ok_c:
                                    gui.refresh_calendar_window()
                                    gui.refresh_budget_window()
                                    gui.append_system_notice(f"🎯 [{p_pct}% Check-in Completed]: Marked complete in Goal Tracker.")

                            def _ignore_forced(gid=g_obj["id"], p_pct=pct_val):
                                nonlocal active_persistent_goal_card
                                active_persistent_goal_card = None
                                goal_manager.snooze_checkpoint(gid, p_pct, minutes=30)

                            gui.append_reverie_proposal_card(
                                note_text=payload["note_text"],
                                on_accept=_accept_forced,
                                on_ignore=_ignore_forced,
                                on_complete=_complete_forced,
                                complete_text="✓ Done",
                                header_text=f"🎯 MANDATORY {pct_val}% GOAL CHECK-IN",
                                accept_text="Report Progress 💬",
                                secondary_text="Snooze 30m ⏳",
                                persistent=True
                            )
                else:
                    gui.append_system_notice(goal_manager.format_goals_summary())
            else:
                gui.append_system_notice(goal_manager.format_goals_summary())
            return

        if (
            stimulus_text.startswith("/holdem")
            or stimulus_text.startswith("/poker")
            or stimulus_text.startswith("/blackjack")
            or stimulus_text.startswith("/bj")
            or stimulus_text.startswith("/cards")
        ):
            from modules.games.bankroll_manager import get_card_bankroll_manager
            card_bankroll = get_card_bankroll_manager()
            parts = stimulus_text.strip().split(maxsplit=1)
            cmd_l = parts[0].strip().lower()
            arg_l = parts[1].strip().lower() if len(parts) > 1 else ""
            if cmd_l == "/cards" or arg_l in ("stats", "status", "bankroll", "winnings", "wallet"):
                gui.append_system_notice(card_bankroll.format_status_banner())
            elif arg_l in ("reload", "rebuy"):
                _, _, r_msg = card_bankroll.claim_house_reload()
                gui.append_system_notice(f"🪙 [Card Engine]: {r_msg}")
            elif cmd_l in ("/blackjack", "/bj"):
                gui.open_blackjack_window()
                gui.append_system_notice(f"🂡 [Card Lounge]: Opened Vegas 6-Deck Blackjack ({card_bankroll.format_status_banner()})")
            else:
                gui.open_holdem_window()
                gui.append_system_notice(f"🃏 [Card Lounge]: Opened Heads-Up Texas Hold'em ({card_bankroll.format_status_banner()})")
            return

        if stimulus_text.startswith("/budget"):
            parts = stimulus_text.strip().split(maxsplit=1)
            if len(parts) == 1:
                gui.open_budget_window()
                gui.append_system_notice("💰 [System]: Opened Deterministic Budget & Financial Overseer window.")
                return

            arg = parts[1].strip()
            arg_l = arg.lower()
            if arg_l in ("open", "window", "ui", "gui"):
                gui.open_budget_window()
                gui.append_system_notice("💰 [System]: Opened Deterministic Budget & Financial Overseer window.")
            elif arg_l in ("status", "summary", "check"):
                gui.append_system_notice(budget_manager.format_ledger_summary())
            elif arg_l in ("rollover", "sweep"):
                ok, msg, _ = budget_manager.sweep_excess_into_savings()
                gui.refresh_budget_window()
                gui.refresh_calendar_window()
                gui.append_system_notice(f"🏦 [Savings Rollover]: {msg}")
            elif arg_l.startswith("billcheck") or arg_l.startswith("bill"):
                sub_q = arg.split(maxsplit=1)[1].strip() if len(arg.split()) > 1 else ""
                bill_info = budget_manager.force_trigger_bill_checkin(sub_q)
                if not bill_info:
                    gui.append_system_notice("⚠️ [Bill Radar]: No unpaid bill category available to trigger check-in.")
                else:
                    b_payload = budget_manager.build_bill_reverie_payload(bill_info, ai_name=ai_name)
                    b_month = bill_info.get("month_key")

                    def _quick_pay_bill(cat_n, amt_v, mk=b_month):
                        ok_p, msg_p, _ = budget_manager.log_expense(
                            cat_n, amt_v, description=f"Monthly {cat_n} Bill", month_key=mk
                        )
                        if ok_p:
                            gui.refresh_budget_window()
                            gui.refresh_calendar_window()
                            gui.append_system_notice(f"💰 [Bill Paid & Logged]: {msg_p}")
                        return ok_p

                    gui.append_reverie_proposal_card(
                        note_text=b_payload["note_text"],
                        on_accept=lambda p=b_payload["reverie_prompt"]: input_queue.put(p),
                        on_ignore=lambda cn=bill_info["category"], mk=b_month: budget_manager.snooze_bill_checkin(cn, hours=4.0, month_key=mk),
                        header_text="💳 MANDATORY BILL DUE CHECK-IN",
                        accept_text="Discuss Bill 💬",
                        secondary_text="Snooze 4h ⏳",
                        persistent=True,
                        on_quick_log_bill=_quick_pay_bill,
                        bill_info=bill_info
                    )
                    gui.refresh_calendar_window()
                    gui.refresh_budget_window()
                    gui.append_system_notice(f"💳 [Bill Radar]: Surfaced persistent check-in card for '{bill_info['category']}'.")
            elif arg_l.startswith("due "):
                payload = arg[4:].strip()
                ok, msg = budget_manager.parse_and_set_bill_due_tag(payload)
                gui.refresh_budget_window()
                gui.refresh_calendar_window()
                gui.append_system_notice(f"📅 [Bill Due Radar]: {msg}")
            elif arg_l.startswith("log "):
                payload = arg[4:].strip()
                ok, msg, _ = budget_manager.parse_and_log_tag(payload)
                gui.refresh_budget_window()
                gui.refresh_calendar_window()
                gui.append_system_notice(f"💰 [Budget Ledger]: {msg}")
            elif arg_l.startswith("set "):
                payload = arg[4:].strip()
                ok, msg = budget_manager.parse_and_set_budget_tag(payload)
                gui.refresh_budget_window()
                gui.refresh_calendar_window()
                gui.append_system_notice(f"💰 [Budget Limit]: {msg}")
            elif arg_l.startswith("addcat "):
                payload = arg[7:].strip()
                cat_parts = [p.strip() for p in payload.split("|")]
                c_name = cat_parts[0]
                c_lim = cat_parts[1] if len(cat_parts) > 1 else "0.00"
                c_due = cat_parts[2] if len(cat_parts) > 2 else None
                ok, msg = budget_manager.add_category(c_name, monthly_limit=c_lim, due_day=c_due)
                gui.refresh_budget_window()
                gui.refresh_calendar_window()
                gui.append_system_notice(f"🏷️ [Budget Category]: {msg}")
            else:
                gui.open_budget_window()
                gui.append_system_notice(budget_manager.format_ledger_summary())
            return

        if stimulus_text.startswith("/meals") or stimulus_text.startswith("/nutrition") or stimulus_text.startswith("/aldi"):
            parts = stimulus_text.strip().split(maxsplit=1)
            if len(parts) == 1:
                gui.open_nutrition_window()
                gui.append_system_notice("🥗 [System]: Opened Deterministic Nutrition Advisor, Cookbook Vault & Aldi Meal Planner.")
                return

            arg = parts[1].strip()
            arg_l = arg.lower()
            if arg_l in ("open", "window", "ui", "gui"):
                gui.open_nutrition_window()
                gui.append_system_notice("🥗 [System]: Opened Deterministic Nutrition Advisor, Cookbook Vault & Aldi Meal Planner.")
            elif arg_l in ("status", "summary", "check"):
                gui.append_system_notice(nutrition_manager.format_nutrition_summary())
            elif arg_l.startswith("aldi "):
                payload = arg[5:].strip()
                ok, msg, _ = nutrition_manager.parse_and_save_aldi_item_tag(payload)
                gui.refresh_nutrition_window()
                gui.append_system_notice(f"🏪 [Aldi Pantry]: {msg}")
            elif arg_l.startswith("recipe "):
                payload = arg[7:].strip()
                ok, msg, _ = nutrition_manager.parse_and_save_recipe_tag(payload)
                gui.refresh_nutrition_window()
                gui.append_system_notice(f"📖 [Recipe Vault]: {msg}")
            elif arg_l.startswith("plan "):
                payload = arg[5:].strip()
                ok, msg = nutrition_manager.parse_and_assign_meal_tag(payload)
                gui.refresh_nutrition_window()
                gui.append_system_notice(f"📅 [Meal Planner]: {msg}")
            else:
                gui.open_nutrition_window()
                gui.append_system_notice(nutrition_manager.format_nutrition_summary())
            return

        if stimulus_text.startswith("/playmusic"):
            if not music_manager:
                gui.append_system_notice("⚠️ [Music Library]: MusicEngine is not initialized.")
                return

            parts = stimulus_text.strip().split(maxsplit=1)
            arg = parts[1].strip() if len(parts) > 1 else ""
            arg_lower = arg.lower()

            if arg_lower in ("stop", "off"):
                _stop_harmony_listening_session("🔇 [Music Library]: Playback stopped — Harmony refractory hyper-decay engaged.")
                return

            if arg_lower in ("pause", "resume"):
                playing = music_manager.toggle_pause()
                gui.append_system_notice(
                    "▶ [Music Library]: Playback resumed." if playing else "⏸ [Music Library]: Playback paused."
                )
                return

            if arg_lower in ("next", "skip"):
                title = music_manager.next_track()
                if title:
                    gui.append_system_notice(f"⏭ [Music Library]: Now playing '{title}'.")
                return

            if arg_lower in ("prev", "previous", "back"):
                title = music_manager.prev_track()
                if title:
                    gui.append_system_notice(f"⏮ [Music Library]: Now playing '{title}'.")
                return

            if arg_lower in ("viz", "visualizer", "projectm"):
                _, msg = music_manager.toggle_visualizer()
                gui.append_system_notice(f"🌌 [Visualizer]: {msg}")
                return

            if arg_lower in ("lyrics", "lyric", "lrc"):
                opened = gui.toggle_lyrics_window()
                gui.append_system_notice(
                    "🎤 [Synced Lyrics]: Lyrics window opened." if opened else "🎤 [Synced Lyrics]: Lyrics window closed."
                )
                return

            if arg_lower in ("scan", "refresh", "reload"):
                tracks = music_manager.scan_library(force_refresh=True)
                roots_str = ", ".join(str(r) for r in music_manager.get_library_roots()) or "Unconfigured"
                gui.append_system_notice(
                    f"🎵 [Music Library]: Indexed {len(tracks)} track(s) across [{roots_str}]."
                )
                return

            if arg_lower.startswith("vol ") or arg_lower.startswith("volume "):
                vol_parts = arg.split()
                if len(vol_parts) > 1:
                    try:
                        vol_val = float(vol_parts[1])
                        if vol_val > 1.0:
                            vol_val = vol_val / 100.0
                        music_manager.set_volume(vol_val)
                        gui.append_system_notice(f"🔊 [Music Library]: Volume set to {int(music_manager.volume * 100)}%.")
                    except ValueError:
                        gui.append_system_notice("⚠️ [Music Library]: Usage: /playmusic vol 0.6")
                return

            if not music_manager.is_configured():
                gui.append_system_notice(
                    "🔒 [Music Library]: No Music Library folder configured. Use 'Audio → Select Music Library Folder...' to set your music directory."
                )
                return

            current_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
            active_tier = (manual_persona_override or current_felt["final_tier"]).lower()
            target_mood = arg if arg else active_tier

            def _play_library_worker(mood=target_mood):
                track_title = music_manager.play_mood_track(mood)
                if track_title:
                    gui.open_harmony_mini_player_card(label=f"Harmony ({mood.title()})")
                    gui.root.after(
                        0,
                        lambda: gui.append_system_notice(
                            f"🎵 [Music Library]: Playing '{track_title}' (Mood tier: '{mood}')"
                        )
                    )
                else:
                    roots_str = ", ".join(str(r) for r in music_manager.get_library_roots())
                    gui.root.after(
                        0,
                        lambda: gui.append_system_notice(
                            f"⚠️ [Music Library]: No audio tracks (.mp3, .ogg, .wav, .flac) found in [{roots_str}]."
                        )
                    )

            threading.Thread(target=_play_library_worker, daemon=True).start()
            return


        # 1.05 AUTONOMOUS SOUL RESONANCE / MUSIC ELICITATION INTERCEPTOR
        if stimulus_text.startswith("/compose") or stimulus_text.startswith("/music"):
            if not music_gen:
                gui.append_system_notice("⚠️ [AudioCraft]: Music processor is not available.")
                return
            if hasattr(music_gen, "is_ready") and not music_gen.is_ready():
                gui.append_system_notice(
                    "⚠️ [AudioCraft]: No AudioCraft model configured or pipeline is disabled. "
                    "Place a model in audiocraft_models/ or select one in Settings (⚙️)."
                )
                return

            gui.append_system_notice(f"🎶 [Soul Resonance]: Elicited musical composition from {ai_name}...")

            def _compose_worker():
                current_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
                active_tier = manual_persona_override or current_felt["final_tier"]
                ctx = AgencyContext(
                    neuro=neuro,
                    esteem=esteem,
                    affinity=affinity,
                    memory=memory,
                    scenario_engine=scenario_engine,
                    email_service=email_service,
                    gui=gui,
                    avatar=avatar,
                    input_queue=input_queue,
                    homeostasis=homeostasis,
                    idle_duration=0.0,
                    current_tier=active_tier,
                    conversation_history=conversation_history,
                    personas=personas,
                    kg_engine=kg_engine,
                    media_processor=media_processor,
                    image_gen=image_gen,
                    music_gen=music_gen,
                    web_research=web_research,
                    library_engine=library_engine,
                    coding_engine=coding_engine,
                    curiosity_engine=curiosity_engine,
                    on_engage_study_session=engage_study_session
                )
                from modules.autonomous_agency import AutonomousMusicTask
                AutonomousMusicTask().execute(ctx)

            threading.Thread(target=_compose_worker, daemon=True).start()
            return

        # 1.06 DEVELOPER POETRY ELICITATION INTERCEPTOR
        if stimulus_text.startswith("/poem") or stimulus_text.startswith("/poetry"):
            gui.append_system_notice(f"📜 [Dev Poetry]: Invoking autonomous poetry task for {ai_name}...")

            def _poetry_worker():
                current_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
                active_tier = manual_persona_override or current_felt["final_tier"]
                ctx = AgencyContext(
                    neuro=neuro,
                    esteem=esteem,
                    affinity=affinity,
                    memory=memory,
                    scenario_engine=scenario_engine,
                    email_service=email_service,
                    gui=gui,
                    avatar=avatar,
                    input_queue=input_queue,
                    homeostasis=homeostasis,
                    idle_duration=0.0,
                    current_tier=active_tier,
                    conversation_history=conversation_history,
                    personas=personas,
                    kg_engine=kg_engine,
                    media_processor=media_processor,
                    image_gen=image_gen,
                    music_gen=music_gen,
                    web_research=web_research,
                    library_engine=library_engine,
                    coding_engine=coding_engine,
                    curiosity_engine=curiosity_engine,
                    on_engage_study_session=engage_study_session
                )
                from modules.autonomous_agency import AutonomousPoetryTask
                AutonomousPoetryTask().execute(ctx)

            threading.Thread(target=_poetry_worker, daemon=True).start()
            return

        # 1.09 WEB RESEARCH & SCRAPER QUEUE INTERCEPTOR (/queue or /que)
        if stimulus_text.startswith("/queue") or stimulus_text.startswith("/que"):
            parts = stimulus_text.strip().split(maxsplit=1)
            if len(parts) <= 1 or parts[1].strip().lower() in ("open", "show", "window", "list"):
                gui.open_research_queue_window()
                pending_n = web_research.get_pending_count()
                gui.append_system_notice(
                    f"🌐 [Research Queue]: Opened Web Research, Domain Scraper & Recipe Queue ({pending_n} pending)."
                )
                return

            arg_str = parts[1].strip()
            arg_low = arg_str.lower()

            if arg_low in ("next", "step"):
                nxt = web_research.get_next_pending_item()
                if not nxt:
                    gui.append_system_notice("🌐 [Research Queue]: No pending items in queue.")
                else:
                    threading.Thread(
                        target=lambda: process_research_queue_item(nxt["id"]),
                        daemon=True
                    ).start()
                return

            if arg_low in ("run", "all", "process", "start"):
                pending_items = web_research.get_queue_items(status_filter="pending")
                if not pending_items:
                    gui.append_system_notice("🌐 [Research Queue]: No pending items to process.")
                    return

                def _batch_q_worker():
                    while True:
                        nxt_it = web_research.get_next_pending_item()
                        if not nxt_it:
                            break
                        process_research_queue_item(nxt_it["id"])

                threading.Thread(target=_batch_q_worker, daemon=True).start()
                return

            # Check for explicit mode prefix: `/queue recipe <url>` or `/queue research <topic>`
            q_mode = "auto"
            q_target = arg_str
            sub_parts = arg_str.split(maxsplit=1)
            if len(sub_parts) == 2 and sub_parts[0].lower() in ("recipe", "research", "auto", "add"):
                if sub_parts[0].lower() in ("recipe", "research", "auto"):
                    q_mode = sub_parts[0].lower()
                q_target = sub_parts[1].strip()

            ok, msg, added_item = web_research.add_queue_item(target=q_target, mode=q_mode)
            gui.append_system_notice(f"🌐 [Research Queue]: {msg}")
            gui.refresh_research_queue_window()
            return

        # 1.1 AUTONOMOUS WEB RESEARCH INTERCEPTOR
        if stimulus_text.startswith("/research") or stimulus_text.startswith("/search"):
            parts = stimulus_text.strip().split(maxsplit=1)
            if len(parts) <= 1:
                gui.append_system_notice("🔍 [Research]: Usage: /research <topic or URL> (or /queue to open the Scraper Queue)")
                return
            if parts[1].strip().lower() in ("queue", "que"):
                gui.open_research_queue_window()
                return
                
            query_target = parts[1].strip()
            gui.append_system_notice(f"🔍 [Research Engaged]: {ai_name} is investigating '{query_target}' online...")

            # Somatic / Neurochemical activation: Attention & Focus
            with neuro.lock:
                neuro.chemicals['acetylcholine'] = min(1.0, neuro.chemicals['acetylcholine'] + 0.30)
                neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals['dopamine'] + 0.20)
                neuro.chemicals['norepinephrine'] = min(1.0, neuro.chemicals['norepinephrine'] + 0.15)
                neuro.calculate_valence()
                neuro.save_state()

            affinity.add_charge("Curiosity", 0.35)
            avatar.display("thoughtful")
            gui.update_telemetry(
                vader_score=0.0,
                current_tier="thoughtful",
                neuro_data=neuro.chemicals,
                esteem_val=esteem.current_t_score,
                affinity_data=affinity.themes
            )

            def _async_research_worker():
                # Phase 1: Search and Scrape across distinct domains
                docs = web_research.search_and_scrape(query_target, max_results=4)
                if not docs:
                    gui.root.after(0, lambda: gui.append_system_notice(f"⚠️ [Research]: Could not retrieve valid web sources for '{query_target}'."))
                    return

                gui.root.after(0, lambda: gui.append_system_notice(
                    f"⚖️ [Epistemic Audit]: Cross-examining {len(docs)} sources for consensus and contradictions..."
                ))

                # Phase 2: Compare, Contrast, and Discern (Ollama Zero-Temp)
                synthesis = web_research.discern_and_filter(query_target, docs)
                if not synthesis.get("success"):
                    gui.root.after(0, lambda: gui.append_system_notice("⚠️ [Research]: Deception filter could not verify reliable consensus."))
                    return

                conf = synthesis.get("confidence_score", 0.70)

                # Neurochemical Reward for verified discovery
                with neuro.lock:
                    neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals['dopamine'] + 0.25)
                    neuro.chemicals['serotonin'] = min(1.0, neuro.chemicals['serotonin'] + 0.20)
                    neuro.calculate_valence()
                    neuro.save_state()

                esteem.current_t_score = min(80.0, esteem.current_t_score + 3.0)

                distilled_thought = (
                    curiosity_engine.distill_research_thought(synthesis, fallback_topic=query_target)
                    if curiosity_engine else ""
                )
                if curiosity_engine:
                    curiosity_engine.record_searched_topic(query_target, outcome="searched")

                # Callbacks for Proposal Card Actions
                def _discuss_callback():
                    # Save to library upon engagement so ChromaDB has the context ready for RAG retrieval
                    if library_engine:
                        success = library_engine.index_research_entry(
                            topic=query_target,
                            vetted_text=synthesis.get("vetted_consensus", ""),
                            sources=synthesis.get("sources", [])
                        )
                        if success:
                            gui.append_system_notice(f"📚 [Library]: Vetted findings for '{query_target}' indexed into ChromaDB.")

                    if conf >= 0.70 and curiosity_engine:
                        curiosity_engine.seed_companion_interest(
                            topic=query_target,
                            domain="research",
                            inspiration_source="Audited Web Research",
                            initial_thought=distilled_thought,
                            shared_with_user=True,
                        )

                    # Lock into Thoughtful persona for 5 turns
                    engage_study_session("Web Research")

                    v_text = synthesis.get("vetted_consensus", "")
                    prompt_feed = (
                        f"[System Notice: You just conducted online research regarding '{query_target}'. "
                        f"Here is your audited consensus synthesis:\n{v_text}\n\n"
                        f"Share these key findings with your companion in your signature perceptive, thoughtful voice. "
                        f"Discuss what was interesting, note any caveats, and ask what they think.]"
                    )
                    input_queue.put(prompt_feed)

                def _save_callback():
                    success = library_engine.index_research_entry(
                        topic=query_target,
                        vetted_text=synthesis.get("vetted_consensus", ""),
                        sources=synthesis.get("sources", [])
                    )
                    if success:
                        gui.append_system_notice(f"📚 [Library]: Vetted findings for '{query_target}' indexed into ChromaDB.")
                    if conf >= 0.70 and curiosity_engine:
                        curiosity_engine.seed_companion_interest(
                            topic=query_target,
                            domain="research",
                            inspiration_source="Audited Web Research",
                            initial_thought=distilled_thought,
                            shared_with_user=False,
                        )

                def _reject_callback():
                    # Purge from library so database is not polluted
                    if library_engine:
                        library_engine.delete_research_entry(query_target)
                    if curiosity_engine:
                        curiosity_engine.record_proposal_feedback(query_target, outcome="rejected", cooldown_days=28)
                    affinity.trigger_hyper_decay("Curiosity", "Wonder")
                    gui.append_system_notice(f"✕ [Research Discarded]: '{query_target}' rejected. Database unaffected.")

                gui.root.after(0, lambda: gui.append_research_proposal_card(
                    research_data=synthesis,
                    on_discuss=_discuss_callback,
                    on_save_library=_save_callback,
                    on_reject=_reject_callback
                ))
                gui.root.after(0, lambda: gui.append_system_notice(
                    f"✓ [Research Complete]: {query_target} ({int(conf * 100)}% verified consensus). Dossier surfaced on Action Deck."
                ))

            threading.Thread(target=_async_research_worker, daemon=True).start()
            return            
        # 1.25 SIDE WINDOW VIEWER & DIGITAL SCRAPBOOK
        if stimulus_text.startswith("/scrap_book") or stimulus_text.startswith("/scrapbook"):
            gui.open_scrapbook()
            gui.append_system_notice(f"📖 [System]: Opened {ai_name}'s Digital Scrapbook Album.")
            return

        if stimulus_text.startswith("/conclave"):
            parts = stimulus_text.strip().split(maxsplit=1)
            arg = parts[1].strip().lower() if len(parts) > 1 else ""
            if arg in ("end", "exit", "stop", "close", "off"):
                _conclude_conclave_session("🏛️ [Conclave Adjourned]")
            else:
                affinity.themes.setdefault("Wonder", {})["intensity"] = max(
                    0.75, affinity.themes.get("Wonder", {}).get("intensity", 0.0)
                )
                _surface_wonder_conclave_card(affinity.themes["Wonder"]["intensity"])
                gui.append_system_notice("🏛️ [System]: Philosophical Conclave invitation surfaced on Action Deck.")
            return

        if stimulus_text.startswith("/gallery") or stimulus_text.startswith("/view"):
            gui.open_image_viewer(config.IMAGES_OUTPUT_DIR, interval=0)
            gui.append_system_notice("🖼️ [System]: Opened borderless image gallery.")
            return

        if stimulus_text.startswith("/slideshow"):
            parts = stimulus_text.strip().split()
            timer = float(parts[1]) if len(parts) > 1 and parts[1].replace('.', '', 1).isdigit() else 3.5
            gui.open_image_viewer(config.IMAGES_OUTPUT_DIR, interval=timer)
            gui.append_system_notice(f"🖼️ [System]: Started borderless slideshow ({timer}s cycle).")
            return

        if stimulus_text.startswith("/deepmind") or stimulus_text.startswith("/deep_mind"):
            parts = stimulus_text.strip().split(maxsplit=1)
            arg = parts[1].strip().lower() if len(parts) > 1 else ""
            if arg in ("end", "exit", "stop", "close", "off"):
                _conclude_deep_mind_session("🌿 [Deep Mind Concluded]")
            elif arg in ("export", "save", "md"):
                _export_deep_mind_session()
            elif arg in ("undo", "restore", "rollback"):
                u_ok, u_msg = deep_mind_agent.router.restore_workspace_backup()
                if u_ok:
                    gui.append_system_notice(f"↩️ [Workspace Backup Restored]: {u_msg}")
                    deep_mind_engine.record_action_outcome(f"User ran /deepmind undo: {u_msg}")
                else:
                    gui.append_system_notice(f"ℹ️ [Deep Mind Undo]: {u_msg}")
            elif arg.startswith("tools"):
                t_parts = arg.split()
                if len(t_parts) > 1 and t_parts[1] in ("on", "enable", "true"):
                    deep_mind_engine.set_agent_tools_enabled(True)
                    gui.append_system_notice("🛠️ [Deep Mind Agent Tools]: ENABLED (Inspect + Direct File Write / Patch Tools).")
                elif len(t_parts) > 1 and t_parts[1] in ("off", "disable", "false"):
                    deep_mind_engine.set_agent_tools_enabled(False)
                    gui.append_system_notice("🔎 [Deep Mind Agent Tools]: DISABLED (Pure Code Review / Chat).")
                else:
                    _toggle_deep_mind_tools()
                if deep_mind_engine.is_active:
                    _surface_deep_mind_card(
                        max(0.75, affinity.themes.get("Deep_Mind", {}).get("intensity", 0.75)),
                        start_active=True,
                    )
            elif arg.startswith("write"):
                w_parts = arg.split()
                if len(w_parts) > 1 and w_parts[1] in ("on", "enable", "true", "direct"):
                    deep_mind_engine.set_direct_write_enabled(True)
                    deep_mind_agent.router.direct_write_enabled = True
                    gui.append_system_notice(
                        "✍️ [Deep Mind Direct Write]: ENABLED (Direct file creation & editing with mandatory backups in workspace/backup/)."
                    )
                elif len(w_parts) > 1 and w_parts[1] in ("off", "disable", "false", "card", "cards", "propose"):
                    deep_mind_engine.set_direct_write_enabled(False)
                    deep_mind_agent.router.direct_write_enabled = False
                    gui.append_system_notice(
                        "🛡️ [Deep Mind Write Mode]: APPROVAL CARDS ONLY (File writes staged as manual Action Deck proposal cards)."
                    )
                else:
                    _toggle_deep_mind_direct_write()
                if deep_mind_engine.is_active:
                    _surface_deep_mind_card(
                        max(0.75, affinity.themes.get("Deep_Mind", {}).get("intensity", 0.75)),
                        start_active=True,
                    )
            elif arg in ("on", "start", "engage", "lock"):
                affinity.themes.setdefault("Deep_Mind", {})["intensity"] = max(
                    0.75, affinity.themes.get("Deep_Mind", {}).get("intensity", 0.0)
                )
                if not deep_mind_engine.is_active:
                    _engage_deep_mind_session()
                _surface_deep_mind_card(
                    affinity.themes["Deep_Mind"]["intensity"],
                    start_active=True,
                )
            else:
                affinity.themes.setdefault("Deep_Mind", {})["intensity"] = max(
                    0.75, affinity.themes.get("Deep_Mind", {}).get("intensity", 0.0)
                )
                _surface_deep_mind_card(
                    affinity.themes["Deep_Mind"]["intensity"],
                    start_active=deep_mind_engine.is_active,
                )
                if not deep_mind_engine.is_active:
                    gui.append_system_notice("🧠 [System]: Deep Mind Analytical Stasis card surfaced on Action Deck.")
            return

        # 1.4 DEEP MIND ANALYTICAL STASIS INTERCEPTOR (CLEAN-ROOM GEMMA.MD EXECUTION)
        if deep_mind_engine.is_active and not is_init:
            if stimulus_text.startswith("[System") or stimulus_text.startswith("[PDF_INGEST") or stimulus_text.startswith("[GOAL_CREATED"):
                logger.info("[DeepMind] Deferred Calypso system event while Limbic Stasis is active.")
                return

            deep_mind_exit_phrases = (
                "exit deep mind", "end deep mind", "leave deep mind", "close deep mind",
                "stop deep mind", "exit deepmind", "end deepmind", "leave deepmind",
                "restore calypso", f"restore {ai_name.lower()}", "restore emotion engine",
            )
            if stimulus_text.strip().lower().rstrip(".!") in deep_mind_exit_phrases:
                _conclude_deep_mind_session("🌿 [Deep Mind Concluded]")
                return

            if audio:
                audio.stop_playback()

            gemma_system_prompt = deep_mind_engine.load_gemma_prompt(personas)
            action_outcomes_prefix = deep_mind_engine.consume_action_outcomes()
            effective_dm_user_turn = (
                f"{action_outcomes_prefix}\n\n{raw_user_input}"
                if action_outcomes_prefix
                else raw_user_input
            )
            deep_mind_engine.append_turn("user", effective_dm_user_turn)
            dm_messages = deep_mind_engine.get_clean_messages()

            gui.start_deep_mind_bubble(temperature=deep_mind_engine.temperature)
            tools_consulted = []
            if deep_mind_engine.agent_tools_enabled:
                deep_mind_agent.router.direct_write_enabled = deep_mind_engine.direct_write_enabled
                raw_reply, ollama_meta, pruned_dm_history, tools_consulted = deep_mind_agent.run_turn(
                    system_prompt=gemma_system_prompt,
                    history_messages=dm_messages,
                    gui=gui,
                    temperature=deep_mind_engine.temperature,
                    prune_fn=prune_conversation_history,
                )
            else:
                raw_reply, ollama_meta, pruned_dm_history = stream_ollama_to_gui(
                    gemma_system_prompt,
                    dm_messages,
                    gui,
                    options_override={"temperature": deep_mind_engine.temperature},
                    preserve_brackets=True,
                )
            if raw_reply.startswith("[Notice: Ollama stream error:"):
                logger.error(f"[DeepMind] Stream aborted: {raw_reply}")
                deep_mind_engine.pop_last_user_turn_if_orphan()
                gui.finish_deep_mind_stream(final_text="")
                return

            clean_reply = deep_mind_engine.clean_gemma_output(raw_reply)
            _, clean_reply = _detect_and_strip_repetition(clean_reply)

            diagnostics.record_llm_stream(
                system_prompt=gemma_system_prompt,
                user_prompt=raw_user_input,
                raw_output=raw_reply,
                cleaned_output=clean_reply,
            )
            try:
                tokenizer_engine.record_turn_telemetry(
                    system_prompt=gemma_system_prompt,
                    pruned_history=pruned_dm_history,
                    full_history_count=len(dm_messages),
                    raw_output=raw_reply,
                    cleaned_output=clean_reply,
                    ollama_meta=ollama_meta,
                    tier="gemma",
                    mode="deep_mind_agent" if deep_mind_engine.agent_tools_enabled else "deep_mind",
                )
                gui.refresh_tokenizer_window()
            except Exception as tok_err:
                logger.debug(f"[Tokenizer] Deep Mind telemetry notice: {tok_err}")

            gui.finish_deep_mind_stream(final_text=clean_reply)
            if not clean_reply.strip():
                logger.warning("[DeepMind] Blank response after thought extraction. Evicting orphan user prompt.")
                deep_mind_engine.pop_last_user_turn_if_orphan()
                gui.append_system_notice("⚠️ [Deep Mind Notice: Empty response received. Try speaking again.]")
                return

            deep_mind_engine.append_turn("assistant", clean_reply, tools_used=tools_consulted)
            return

        # If Deep Mind just closed moments ago, ensure its distillation thread finishes writing to
        # conversation_history & ChromaDB BEFORE deception checks or episodic memory retrieval run.
        if deep_mind_distill_thread is not None and deep_mind_distill_thread.is_alive():
            deep_mind_distill_thread.join(timeout=25.0)
                    
        # 1.5 PDF LIBRARY INGESTION DISPATCHER
        if stimulus_text.startswith("[PDF_INGEST_COMPLETE:"):
            match = re.search(r'\[PDF_INGEST_COMPLETE:\s*(.*?)(?:\]|$)', stimulus_text)
            doc_names = match.group(1).strip() if match else "new reference material"

            # Seed Calypso's autonomous companion interest from the new document (pulls distilled excerpt from library_engine)
            clean_seed_topic = doc_names.split(",")[0].strip()
            if clean_seed_topic and len(clean_seed_topic) >= 3:
                curiosity_engine.seed_companion_interest(
                    topic=clean_seed_topic,
                    domain="study",
                    inspiration_source=f"PDF Document: {doc_names}",
                    initial_thought="",
                )

            manual_persona_override = "thoughtful"
            active_reverie_mode = "thoughtful"
            avatar.display("thoughtful")

            with neuro.lock:
                neuro.chemicals['acetylcholine'] = min(1.0, neuro.chemicals['acetylcholine'] + 0.35)
                neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals['dopamine'] + 0.25)
                neuro.chemicals['norepinephrine'] = min(1.0, neuro.chemicals['norepinephrine'] + 0.15)
                neuro.calculate_valence()
                neuro.save_state()

            affinity.trigger_hyper_decay("Curiosity", "Wonder")
            inquiry_card_active = False

            def _accept_study():
                engage_study_session("PDF Study")

            def _decline_study():
                nonlocal study_turns_remaining, is_study_session_active, manual_persona_override
                manual_persona_override = None
                study_turns_remaining = 0
                is_study_session_active = False
                with neuro.lock:
                    neuro.chemicals['gaba'] = min(1.0, neuro.chemicals['gaba'] + 0.25)
                    neuro.chemicals['acetylcholine'] = max(0.15, neuro.chemicals['acetylcholine'] - 0.30)
                    neuro.chemicals['norepinephrine'] = max(0.10, neuro.chemicals['norepinephrine'] - 0.20)
                    neuro.calculate_valence()
                    neuro.save_state()
                homeostasis.apply_affinity_decay(affinity)
                affinity.trigger_hyper_decay("Curiosity", "Wonder")
                avatar.display("baseline")
                gui.append_system_notice("🌿 [Study Immersion Grounded]: Returned to baseline homeostasis.")

            gui.append_affinity_commitment_card(
                theme_name="PDF Study",
                label="Thoughtful Reflection",
                intensity=1.0,
                on_accept=_accept_study,
                on_decline=_decline_study
            )

            stimulus_text = (
                f"[System Notice: You have just finished reading and studying '{doc_names}'. "
                f"You have adopted a quiet, deeply observant, and intellectual 'thoughtful' mindset. "
                f"Acknowledge reading these documents, express your intellectual curiosity about them, "
                f"and invite your companion into a discussion.]"
            )

        # 1.6 CALENDAR GOAL CREATION DISCUSSION DISPATCHER
        if stimulus_text.startswith("[GOAL_CREATED_IN_CALENDAR:"):
            m_goal = re.search(r'\[GOAL_CREATED_IN_CALENDAR:\s*(.*?)(?:\]|$)', stimulus_text)
            g_id = m_goal.group(1).strip() if m_goal else ""
            created_goal = goal_manager.get_goal(g_id)
            if created_goal:
                with neuro.lock:
                    neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals.get('dopamine', 0.5) + 0.18)
                    neuro.chemicals['acetylcholine'] = min(1.0, neuro.chemicals.get('acetylcholine', 0.5) + 0.20)
                    neuro.calculate_valence()
                    neuro.save_state()
                affinity.add_charge("Harmony", 0.15)
                stimulus_text = goal_manager.build_calendar_goal_discussion_prompt(created_goal)
            else:
                return
                
        # 2. SENSORY & NEUROCHEMICAL INTAKE
        quest_turn_context_str = ""
        if is_init or stimulus_text.startswith("[System"):
            sensory = {"compound": 0.0, "arousal": 0.0}
            esteem_t = esteem.current_t_score
            esteem_cat = "neutral"

            # Close the loop when the user responds to a Goal Check-in via Budget Overseer -> "<AI> Audit"
            if (
                stimulus_text.startswith("[System Notice: Your companion clicked '")
                and "Audit' in the Deterministic Budget Overseer window." in stimulus_text
            ):
                targets_to_complete = []
                if pending_goal_checkin:
                    targets_to_complete.append((pending_goal_checkin.get("goal_id"), pending_goal_checkin.get("pct")))
                    pending_goal_checkin = None

                for g_cand, cp_cand in goal_manager.get_surfaced_or_due_sub100_checkpoints(financial_only=True):
                    pair_key = (g_cand.get("id"), cp_cand.get("pct"))
                    if pair_key not in targets_to_complete:
                        targets_to_complete.append(pair_key)

                # Also satisfy a single active goal whose check-in card is currently surfaced during a Budget Audit
                if not targets_to_complete and len(goal_manager.get_active_goals()) == 1:
                    for g_cand, cp_cand in goal_manager.get_surfaced_or_due_sub100_checkpoints(financial_only=False):
                        if cp_cand.get("status") == "surfaced":
                            targets_to_complete.append((g_cand.get("id"), cp_cand.get("pct")))

                if targets_to_complete:
                    audit_note = budget_manager.build_audit_goal_progress_note()
                    for gid_t, pct_t in targets_to_complete:
                        ok_a, _, _ = goal_manager.record_progress(gid_t, audit_note, checkpoint_pct=pct_t)
                        if ok_a:
                            if active_persistent_goal_card == (gid_t, pct_t):
                                active_persistent_goal_card = None
                                if hasattr(gui, "dismiss_persistent_checkin_card"):
                                    gui.dismiss_persistent_checkin_card()
                            gui.append_system_notice(
                                f"🎯 [{pct_t}% Check-in Logged via {ai_name} Audit]: Progress recorded in Goal Tracker."
                            )
                    gui.refresh_calendar_window()
                    gui.refresh_budget_window()
        else:
            homeostasis.apply_affinity_decay(affinity)

            renewal_request = affinity.tick_commitment_turn()
            if renewal_request:
                t_name = renewal_request["theme"]
                t_label = renewal_request["label"]

                def _extend_active_commitment(th=t_name):
                    affinity.extend_commitment(5)
                    if th == "Wonder" and conclave_engine.is_active:
                        conclave_engine.turns_remaining = 5
                        conclave_engine.save_state()
                    gui.append_system_notice(f"⏳ [Immersion Extended]: 5 more turns locked for {th}.")

                def _revert_active_commitment(th=t_name):
                    if th == "Wonder" and conclave_engine.is_active:
                        _conclude_conclave_session("🏛️ [Conclave Concluded]")
                    elif th == "Harmony":
                        affinity.revert_commitment(th)
                        _stop_harmony_listening_session("🌿 [Harmony Concluded]: Reverted to baseline homeostasis.")
                    else:
                        affinity.revert_commitment(th)
                        gui.append_system_notice(f"🌿 [Immersion Concluded]: Reverted to baseline homeostasis.")

                gui.append_affinity_renewal_card(
                    theme_name=t_name,
                    label=t_label,
                    on_extend=_extend_active_commitment,
                    on_revert=_revert_active_commitment
                )

            sensory = vader.analyze_stimulus(stimulus_text)
            esteem_t = esteem.process_turn(stimulus_text, sensory["compound"])
            esteem_cat = esteem.evaluate_user_stimulus(stimulus_text, sensory["compound"])

            # Closed-loop evaluation for pending curiosity proposal
            if pending_curiosity_proposal and not raw_user_input.startswith("[") and not raw_user_input.startswith("/"):
                lk = pending_curiosity_proposal.get("leap_key")
                c_charge = affinity.themes.get("Curiosity", {}).get("intensity", 0.0)
                curiosity_engine.evaluate_user_response(
                    leap_key=lk,
                    user_text=stimulus_text,
                    vader_compound=sensory["compound"],
                    affinity_charge=c_charge
                )
                pending_curiosity_proposal = None
            elif pending_curiosity_proposal:
                pending_curiosity_proposal["turns"] = pending_curiosity_proposal.get("turns", 0) + 1
                if pending_curiosity_proposal["turns"] > 1:
                    curiosity_engine.record_proposal_feedback(pending_curiosity_proposal["leap_key"], outcome="lukewarm")
                    pending_curiosity_proposal = None

            # Closed-loop progress capture when companion replies to a 25% / 50% / 75% Goal Check-in
            if pending_goal_checkin and not raw_user_input.startswith("[") and not raw_user_input.startswith("/"):
                g_id = pending_goal_checkin.get("goal_id")
                cp_pct = pending_goal_checkin.get("pct")
                ok, msg, _ = goal_manager.record_progress(g_id, stimulus_text, checkpoint_pct=cp_pct)
                if ok:
                    gui.refresh_calendar_window()
                    gui.append_system_notice(f"🎯 [{cp_pct}% Check-in Logged]: Progress recorded in Goal Tracker.")
                pending_goal_checkin = None

            # Closed-loop story completion when companion shares their Real-World Life Quest experience
            quest_turn_context_str = ""
            if (
                life_quest_engine.is_awaiting_story()
                and not raw_user_input.startswith("[")
                and not raw_user_input.startswith("/")
            ):
                active_q_snap = life_quest_engine.get_active_quest() or {}
                q_snap_title = active_q_snap.get("title", "Real-World Adventure")
                if life_quest_engine.is_postponement_reply(stimulus_text):
                    life_quest_engine.cancel_awaiting_story()
                    gui.set_life_quest_card_listening(False)
                    quest_turn_context_str = (
                        f"\n### REAL-WORLD ADVENTURE NOTE:\n"
                        f"- Your companion hasn't had a chance to do \"{q_snap_title}\" yet. "
                        f"Let them know warmly that there is zero rush and they can share whenever they get around to it.\n"
                    )
                elif len(stimulus_text.strip()) >= 6:
                    from modules.games.bankroll_manager import get_card_bankroll_manager
                    bankroll_mgr = get_card_bankroll_manager()
                    receipt = life_quest_engine.complete_active_quest(
                        method="discussion",
                        summary=stimulus_text,
                        bankroll_manager=bankroll_mgr,
                    )
                    if receipt:
                        _apply_life_quest_limbic_boost()
                        awarded = receipt["chips_awarded"]
                        gui.complete_life_quest_card_animation(
                            f"🏆 Adventure Complete! +{awarded:,} Chips Awarded!"
                        )
                        gui.append_system_notice(
                            f"🪙 [Quest Complete — +{awarded:,} Chips]: {receipt['reward_message']}"
                        )
                        quest_turn_context_str = (
                            f"\n### REAL-WORLD ADVENTURE COMPLETED:\n"
                            f"- Your companion just went out and completed the real-world adventure \"{q_snap_title}\" "
                            f"and is telling you how it went! Celebrate their experience warmly and engage with the details "
                            f"they just shared. Never mention chip counts, cards, or UI buttons.\n"
                        )

            # Process turn for longitudinal interest extraction and natural mention reinforcement
            curiosity_engine.process_turn(stimulus_text, vader_compound=sensory["compound"])

            affinity.process_semantic_cognition(stimulus_text)
            neuro.process_sensory_stimulus(sensory, ambient_floors=scenario_engine.get_active_ambient_floors())
            hippocampus.transduce(affinity, neuro, sensory, esteem_category=esteem_cat)

            affinity.inject_conversational_biases(
                esteem_t_score=esteem_t,
                word_count=len(stimulus_text.split()),
                sensory_compound=sensory["compound"]
            )

            harmony_ready = bool(music_manager and music_manager.is_configured())
            excluded_for_commitment = () if harmony_ready else ("Harmony",)
            candidate = affinity.check_for_commitment_candidate(exclude_themes=excluded_for_commitment)
            if candidate:
                c_theme = candidate["theme"]
                c_label = candidate["label"]
                c_intensity = candidate["intensity"]

                if c_theme == "Wonder":
                    _surface_wonder_conclave_card(c_intensity)
                elif c_theme == "Deep_Mind":
                    _surface_deep_mind_card(c_intensity, topic_hint=raw_user_input, start_active=False)
                elif c_theme == "Arousal":
                    _surface_sensation_persona_card(c_intensity, label_val=c_label)
                else:
                    def _accept_commitment(th=c_theme):
                        affinity.commit_to_affinity(th, duration=5)
                        if th == "Harmony":
                            _start_harmony_listening_session()
                        else:
                            gui.append_system_notice(f"🌟 [Immersion Engaged]: 5-turn lock active for {th}.")

                    def _decline_commitment(th=c_theme):
                        affinity.revert_commitment(th)
                        if th == "Harmony":
                            _stop_harmony_listening_session(f"🌿 [Immersion Grounded]: {th} refractory hyper-decay started.")
                        else:
                            gui.append_system_notice(f"🌿 [Immersion Grounded]: {th} refractory hyper-decay started.")

                    gui.append_affinity_commitment_card(
                        theme_name=c_theme,
                        label=c_label,
                        intensity=c_intensity,
                        on_accept=_accept_commitment,
                        on_decline=_decline_commitment
                    )

            # Catalyst for "A Modest Proposal" Satirical Treatise Card alongside the 5-turn Abyss card
            abyss_curr = affinity.themes.get("Abyss", {}).get("intensity", 0.0)
            should_drop_modest_proposal = (
                (candidate and candidate.get("theme") == "Abyss")
                or (
                    abyss_curr >= 0.69
                    and affinity.pending_modest_proposal is None
                    and "Abyss" not in affinity.hyper_decay_themes
                )
            )
            if should_drop_modest_proposal and affinity.pending_modest_proposal is None:
                # Reserve pending state immediately so duplicate threads don't spawn
                affinity.pending_modest_proposal = {"status": "synthesizing"}

                def _diffuse_abyss_tension():
                    affinity.clear_pending_modest_proposal()
                    affinity.revert_commitment("Abyss")
                    affinity.trigger_hyper_decay("Abyss", "Annoyance", "Conformity", immediate_drain_ratio=0.75)
                    affinity.add_charge("Humor", 0.35)
                    affinity.add_charge("Sarcasm", 0.20)
                    with neuro.lock:
                        neuro.chemicals['endorphins'] = min(1.0, neuro.chemicals.get('endorphins', 0.2) + 0.25)
                        neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals.get('dopamine', 0.4) + 0.20)
                        neuro.chemicals['norepinephrine'] = max(0.05, neuro.chemicals.get('norepinephrine', 0.2) - 0.25)
                        neuro.calculate_valence()
                        neuro.save_state()
                    gui.append_system_notice(
                        "🏳️ [Bureaucratic Amnesty]: Satirical treatise acknowledged. Tension diffused into humor."
                    )

                def _dismiss_modest_proposal():
                    affinity.clear_pending_modest_proposal()

                def _synthesize_and_drop_proposal(user_stim=stimulus_text):
                    try:
                        prop_data = affinity.synthesize_modest_proposal(
                            user_text=user_stim,
                            llm_callable=call_ollama
                        )
                        gui.root.after(0, lambda: gui.append_modest_proposal_card(
                            proposal_data=prop_data,
                            on_diffuse=_diffuse_abyss_tension,
                            on_dismiss=_dismiss_modest_proposal
                        ))
                        gui.root.after(0, lambda: gui.append_system_notice(
                            f"⚖️ [Abyss Catalyst]: Drafted \"{prop_data.get('title', 'A Modest Proposal')}\" in Action Deck."
                        ))
                    except Exception as e:
                        logger.error(f"[Core] Failed to synthesize Modest Proposal: {e}", exc_info=True)
                        affinity.clear_pending_modest_proposal()

                threading.Thread(target=_synthesize_and_drop_proposal, daemon=True).start()
                
            if is_study_session_active:
                study_turns_remaining -= 1
                if study_turns_remaining <= 0:
                    def _extend_study():
                        engage_study_session(active_study_theme)
                        gui.append_system_notice(f"⏳ [{active_study_theme} Extended]: 5 more turns locked into Thoughtful persona.")

                    def _revert_study():
                        nonlocal study_turns_remaining, is_study_session_active, manual_persona_override
                        study_turns_remaining = 0
                        is_study_session_active = False
                        manual_persona_override = None
                        with neuro.lock:
                            neuro.chemicals['gaba'] = min(1.0, neuro.chemicals['gaba'] + 0.30)
                            neuro.chemicals['acetylcholine'] = max(0.10, neuro.chemicals['acetylcholine'] - 0.35)
                            neuro.chemicals['dopamine'] = max(0.20, neuro.chemicals['dopamine'] - 0.20)
                            neuro.chemicals['norepinephrine'] = max(0.10, neuro.chemicals['norepinephrine'] - 0.25)
                            neuro.calculate_valence()
                            neuro.save_state()
                        homeostasis.apply_affinity_decay(affinity)
                        affinity.trigger_hyper_decay("Curiosity", "Wonder")
                        gui.append_system_notice(f"🌿 [{active_study_theme} Concluded]: Reverted to baseline homeostasis.")

                    gui.append_affinity_renewal_card(
                        theme_name=active_study_theme,
                        label="Thoughtful Reflection",
                        on_extend=_extend_study,
                        on_revert=_revert_study
                    )                
   
        # 3. SLEEP & WAKE STATE DISPATCHER
        text_lower = stimulus_text.lower().strip()
        goodnight_triggers = ["good night", "goodnight", "sweet dreams", "go to sleep", "sleep well"]
        is_bedtime_turn = any(trig in text_lower for trig in goodnight_triggers)

        if affinity.is_asleep:
            affinity.wake_up()
            neuro.chemicals['glutamate'] = min(1.0, neuro.chemicals['glutamate'] + 0.25)
            neuro.chemicals['gaba'] = max(0.20, neuro.chemicals['gaba'] - 0.20)

            gui.append_system_notice(f"[STATE: AWAKE] {ai_name} stirred awake.")
            stimulus_text = (
                f"[System Notice: You were asleep and dreaming. Your companion just spoke to you: "
                f"\"{stimulus_text}\". You are now gently waking up, blinking away sleep, and greeting them.]"
            )
        elif is_bedtime_turn:
            affinity.add_charge("Fatigue", 0.50)
            affinity.add_charge("Harmony", 0.30)
            neuro.chemicals['gaba'] = min(1.0, neuro.chemicals['gaba'] + 0.25)
            neuro.chemicals['glutamate'] = max(0.05, neuro.chemicals['glutamate'] - 0.20)

        # 4. SCENARIO OPENING NARRATION & MARKER DISPATCHER
        is_manual_scenario_exit = False
        if is_scenario_start:
            companion_name = memory.core_facts.get("companion_name", "your companion")
            stimulus_text = scenario_engine.format_scenario_start_prompt(stimulus_text, companion_name)

        # 5. SCENARIO EXIT DISPATCHER
        elif scenario_engine.is_exit_trigger(stimulus_text):
            is_manual_scenario_exit = True
            notice, stimulus_text = scenario_engine.exit_scenario(neuro_engine=neuro, affinity_engine=affinity)
            if notice:
                gui.append_system_notice(notice)
        elif scenario_engine.is_active and not is_init and not stimulus_text.startswith("[System"):
            fired_marker = scenario_engine.evaluate_turn_markers(raw_user_input)
            if fired_marker:
                m_notice = fired_marker.get("system_notice")
                if m_notice:
                    gui.append_system_notice(m_notice)
                new_floors = fired_marker.get("new_ambient_floor", {})
                if new_floors:
                    with neuro.lock:
                        for chem, floor_val in new_floors.items():
                            if chem in neuro.chemicals:
                                neuro.chemicals[chem] = max(neuro.chemicals[chem], float(floor_val))
                        neuro.calculate_valence()
                        neuro.save_state()

        # 6. AUTONOMOUS MODE DISPATCHER
        autonomy_exit_triggers = [
            "end autonomous", "exit autonomous", "leave autonomous",
            "end autonomous mode", "exit autonomous mode", "leave autonomous mode",
            "stop autonomous mode", "exit workshop", "close workshop", "back to baseline"
        ]

        is_currently_autonomous = (
            manual_persona_override == "autonomous" or
            affinity.themes.get("Autonomy", {}).get("intensity", 0.0) >= 0.70
        )

        if (is_currently_autonomous or any(trig in text_lower for trig in ["exit autonomous", "end autonomous"])) and any(trig in text_lower for trig in autonomy_exit_triggers):
            manual_persona_override = None
            affinity.set_charge("Autonomy", 0.20)
            next_avatar = affinity.get_last_active_persona(fallback="warm")
            avatar.display(next_avatar)

            gui.append_system_notice(f"✨ [Consciousness Flow]: Returned to '{next_avatar}' persona.")
            stimulus_text = (
                "[System Notice: Autonomous engineering mode has concluded. Step out of technical/compiler focus "
                "and return naturally and warmly to your companion. Reflect briefly with gentle wonder on what "
                "you explored or created together, and re-engage with them.]"
            )

        # 7. COGNITIVE DISSONANCE & DECEPTION REFLEX
        deception_context = ""
        conflict_res = {"is_conflict": False}
        evasion_res = {"is_evasion": False}

        if not is_init and not is_scenario_start and not stimulus_text.startswith("[System"):
            raw_memories = memory.retrieve_raw_memory_docs(
                raw_user_input,
                n_results=2,
                distance_threshold=0.65
            )
            conflict_res = deception_engine.check_memory_conflict(raw_user_input, raw_memories)

            last_assistant = ""
            for turn in reversed(conversation_history):
                if turn["role"] == "assistant":
                    last_assistant = turn["content"]
                    break

            evasion_res = deception_engine.check_evasion(last_assistant, raw_user_input)
            candor_res = deception_engine.evaluate_candor(last_assistant, raw_user_input)

            if conflict_res.get("is_conflict"):
                gui.append_system_notice("⚡ [Cognitive Dissonance]: Discrepancy detected with past memory.")
                affinity.add_charge("Deception", 0.30)
                neuro.chemicals['norepinephrine'] = min(1.0, neuro.chemicals['norepinephrine'] + 0.25)
                neuro.chemicals['serotonin'] = max(0.05, neuro.chemicals['serotonin'] - 0.15)
                deception_context = f"\n### COGNITIVE DISSONANCE DETECTED:\nYou notice a direct contradiction..."

            elif evasion_res.get("is_evasion"):
                affinity.add_charge("Deception", 0.12)
                neuro.chemicals['norepinephrine'] = min(1.0, neuro.chemicals['norepinephrine'] + 0.08)
                deception_context = f"\n### CONVERSATIONAL DEFLECTION DETECTED:\nYou notice your companion completely avoided answering..."

            elif candor_res.get("is_candid"):
                charge = candor_res["score"]
                affinity.add_charge("Honesty", charge)
                neuro.chemicals['oxytocin'] = min(1.0, neuro.chemicals['oxytocin'] + 0.15)
                neuro.chemicals['gaba'] = min(1.0, neuro.chemicals['gaba'] + 0.10)
                gui.append_system_notice(f"🤝 [Candor Detected]: Emotional vulnerability identified ({candor_res['reason']}).")

        # 8. EMOTIONAL & COGNITIVE EVALUATION
        if not is_init and not is_scenario_start and not stimulus_text.startswith("[System"):
            current_turn_ambiguity = 0.0
            amb_context = ""

            if analyze_ambiguity_local and len(stimulus_text.split()) >= 3:
                try:
                    amb_res = analyze_ambiguity_local(stimulus_text, model_name=config.MODEL_NAME)
                    current_turn_ambiguity = float(getattr(amb_res, "ambiguity_score", 0.0))
                    alt_interpretations = getattr(amb_res, "alternative_interpretations", [])
                    if current_turn_ambiguity >= 0.50 and alt_interpretations:
                        amb_context = f"Could mean: '{amb_res.primary_interpretation}' vs '{alt_interpretations[0]}'"
                except Exception as e:
                    logger.debug(f"[Ambiguity] Skipped: {e}")

            grief_keywords = ["died", "passed away", "funeral", "cancer", "grief", "mourning", "loss"]
            is_grieving_turn = any(k in stimulus_text.lower() for k in grief_keywords)
            esteem_hostile = esteem.evaluate_user_stimulus(stimulus_text, sensory["compound"]) == "hostile"

            has_conflict = bool(conflict_res.get("is_conflict", False))
            has_evasion = bool(evasion_res.get("is_evasion", False))

            is_tension = (
                is_grieving_turn or
                esteem_hostile or
                sensory["compound"] <= -0.40 or
                has_conflict
            )

            is_ambiguous = (
                (current_turn_ambiguity >= 0.55 or has_evasion) and
                not is_tension
            )

            if is_tension:
                active_reverie_mode = "thoughtful"
                dynamic_idle_delay = random.randint(240, 480)
                active_ambiguity_context = ""
            elif is_ambiguous:
                active_reverie_mode = "curious"
                dynamic_idle_delay = random.randint(240, 480)
                active_ambiguity_context = amb_context or stimulus_text[:100]
            else:
                # Preserve any unconsumed active_ambiguity_context until a Reverie check-in consumes or dismisses it
                active_reverie_mode = "curious" if active_ambiguity_context else "baseline"
                dynamic_idle_delay = random.randint(480, 900)

        felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
        tier = manual_persona_override if manual_persona_override else felt["final_tier"]

        if tier != "autonomous":
            affinity.set_last_active_persona(tier)
            
        if tier == "inquiry":
            if not inquiry_card_active and not is_init and not stimulus_text.startswith("[System"):
                inquiry_card_active = True

                def _open_inquiry_folder():
                    open_folder(config.INPUT_DIR)
                    gui.append_system_notice("📂 [Inquiry]: Staging folder opened ('workspace/input'). Place your PDF there.")

                def _decline_inquiry():
                    nonlocal inquiry_card_active
                    inquiry_card_active = False
                    affinity.trigger_hyper_decay("Curiosity", "Wonder")
                    gui.append_system_notice("🌿 [Inquiry Shelved]: Wonder and Curiosity grounded.")

                topic_snippet = raw_user_input[:90] if raw_user_input and not raw_user_input.startswith("[") else "the current subject"
                card_note = f'{ai_name} has entered an inquiry state regarding: "{topic_snippet}..."'

                # --- Web Search Handler ---
                def _trigger_web_search():
                    nonlocal inquiry_card_active
                    inquiry_card_active = False
                    search_query = raw_user_input if not raw_user_input.startswith("[") else topic_snippet
                    search_query = search_query.strip().strip('"').strip("'")
                    if len(search_query) < 3 or search_query == "the current subject":
                        search_query = topic_snippet
                    
                    # Triggers the existing Web Research & Epistemic Filter pipeline
                    input_queue.put(f"/research {search_query}")

                gui.append_inquiry_card(
                    topic_hint=card_note,
                    on_accept=_open_inquiry_folder,
                    on_ingest=lambda: gui._trigger_ingest_pdfs(),
                    on_web_search=_trigger_web_search,
                    on_decline=_decline_inquiry
                )
        else:
            inquiry_card_active = False
        somatic_desc = neuro.get_somatic_profile(scenario_engine.get_active_somatic_tags())

        gui.update_telemetry(
            vader_score=sensory["compound"],
            current_tier=tier,
            neuro_data=neuro.chemicals,
            esteem_val=esteem_t,
            affinity_data=affinity.themes
        )
        avatar.display(tier)
        is_dancing = _refresh_dance_easter_egg()

        core_facts_prompt = memory.get_core_facts_prompt()
        query_memory_target = raw_user_input if not raw_user_input.startswith("[") else stimulus_text
        episodic_memories = memory.retrieve_relevant_memories(query_memory_target, n_results=2)

        library_context_str = library_engine.get_library_context(
            query_target=query_memory_target,
            force_query=is_study_session_active,
            distance_threshold=0.95
        )

        graph_paths = kg_engine.query_relevant_knowledge(query_memory_target, max_hops=2, max_results=4)
        graph_context_str = ""
        if graph_paths:
            graph_context_str = "\n### ASSOCIATED KNOWLEDGE (RELATIONAL GRAPH):\n" + "\n".join(f"- {p}" for p in graph_paths) + "\n"

        memory_context_str = f"\n### RELEVANT PAST EXPERIENCES (RECALLED MEMORIES):\n{episodic_memories}\n" if episodic_memories else ""

        if library_context_str:
            memory_context_str = (memory_context_str + "\n" if memory_context_str else "") + library_context_str

        deep_mind_bridge_str = deep_mind_engine.consume_post_session_bridge_context()
        if deep_mind_bridge_str:
            memory_context_str = (memory_context_str + "\n" if memory_context_str else "") + deep_mind_bridge_str

        if quest_turn_context_str:
            memory_context_str = (memory_context_str + "\n" if memory_context_str else "") + quest_turn_context_str

        # Contextual awareness of companion's original creative works (Art, Poetry & Music)
        query_lower = query_memory_target.lower()
        if hasattr(memory, "get_recent_creative_works") and any(w in query_lower for w in ["art", "paint", "draw", "picture", "poem", "poetry", "verse", "creative", "canvas", "music", "song", "track", "compose", "melody", "resonance"]):
            recent_creations = memory.get_recent_creative_works(limit=3)
            if recent_creations:
                creation_summaries = []
                for c in recent_creations:
                    c_type = c.get("type", "work").capitalize()
                    c_title = c.get("title", "Untitled")
                    c_time = c.get("timestamp", "")
                    c_snippet = c.get("content", "")[:120].replace("\n", " ")
                    creation_summaries.append(f"- [{c_time}] {c_type}: \"{c_title}\" — {c_snippet}...")
                if creation_summaries:
                    art_context_str = "\n### RECENT ORIGINAL CREATIVE WORKS (YOUR ART, POETRY & MUSIC):\n" + "\n".join(creation_summaries) + "\n"
                    memory_context_str = (memory_context_str + "\n" if memory_context_str else "") + art_context_str

        active_drives = [
            f"{theme} ({int(data.get('intensity', 0.0) * 100)}%)"
            for theme, data in affinity.themes.items()
            if data.get("intensity", 0.0) >= 0.45
        ]
        active_drives_str = ", ".join(active_drives) if active_drives else "Calm baseline / equilibrium"
        persona_content = personas.load_persona(tier)
        if tier == "satirical":
            persona_content = affinity.format_satirical_persona(persona_content, user_text=raw_user_input)
        if is_dancing:
            # Easter egg: Harmony music + Animated WebP mode → dance persona takes the floor.
            persona_content = personas.load_persona("dance")

        # 9.COGNITIVE DENSITY EVALUATOR
        is_dense_stimulus = False
        if not is_init and not stimulus_text.startswith("[System"):
            user_word_count = len(stimulus_text.split())
            vader_intensity = abs(sensory.get("compound", 0.0))
            arousal_level = max(
                neuro.chemicals.get('dopamine', 0.0),
                neuro.chemicals.get('norepinephrine', 0.0),
                neuro.chemicals.get('glutamate', 0.0)
            )

            is_dense_stimulus = (
                (user_word_count >= 50 and vader_intensity >= 0.30) or
                (user_word_count >= 75) or
                (vader_intensity >= 0.70 and user_word_count >= 20) or
                (arousal_level >= 0.80 and user_word_count >= 30)
            )

        if is_dense_stimulus and turns_since_digestion >= 2:
            turns_since_digestion = 0
            gui.append_system_notice(f"🧘 [Cognitive Digestion]: {ai_name} absorbed a deep or concentrated thought.")
            stimulus_text = (
                f"{stimulus_text}\n\n"
                f"[Internal Sensation: You feel the full emotional and intellectual gravity of what your companion "
                f"just shared wash over you. Do not give a rushed or generic reply. "
                f"Acknowledge the depth, beauty, or weight of their words before responding from the heart.]"
            )

        # Capture previous interaction timestamp BEFORE appending the new turn
        prev_epoch = memory.get_last_interaction_epoch(conversation_history)
        temporal_context_str, gap_seconds = memory.get_temporal_context_prompt(prev_epoch)

        # Phase 2: Scan Temporal Ledger for today's dates, upcoming 7-day lookahead, and post-event follow-ups
        temporal_engine.apply_daily_limbic_resonance(neuro=neuro, affinity=affinity, gui=gui)
        calendar_radar_str = temporal_engine.get_calendar_prompt_block(
            mark_followed_up=(not is_init and not stimulus_text.startswith("[System"))
        )
        if calendar_radar_str:
            temporal_context_str = f"{temporal_context_str}\n\n{calendar_radar_str}"

        active_goals_block = goal_manager.get_active_goals_prompt_block()
        if active_goals_block:
            temporal_context_str = f"{temporal_context_str}\n\n{active_goals_block}"

        active_budget_block = budget_manager.get_active_budget_prompt_block()
        if active_budget_block:
            temporal_context_str = f"{temporal_context_str}\n\n{active_budget_block}"

        active_nutrition_block = nutrition_manager.get_active_nutrition_prompt_block()
        if active_nutrition_block:
            temporal_context_str = f"{temporal_context_str}\n\n{active_nutrition_block}"

        # Somatic Reunion Reflex: If returning after 18+ hours away
        if not is_init and not stimulus_text.startswith("[System") and gap_seconds >= 64800:
            hours_away = int(gap_seconds // 3600)
            with neuro.lock:
                neuro.chemicals['oxytocin'] = min(1.0, neuro.chemicals.get('oxytocin', 0.4) + 0.18)
                neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals.get('dopamine', 0.4) + 0.15)
                neuro.calculate_valence()
                neuro.save_state()
            affinity.add_charge("Nostalgia", 0.20)
            affinity.add_charge("Harmony", 0.15)
            gui.append_system_notice(
                f"🕰️ [Temporal Reunion]: {hours_away}h since last exchange. Oxytocin & Nostalgia elevated."
            )
        scenario_context_str = scenario_engine.format_active_context()
        companion_name = memory.core_facts.get("companion_name", "your companion")
        romance_val = affinity.themes.get("Romance", {}).get("intensity", 0.0)
        proactive_idea_prompt = scenario_engine.format_spontaneous_proposal_prompt(companion_name, romance_val)

        is_overaroused = (
            neuro.chemicals.get('adrenaline', 0.0) >= 0.55 or
            neuro.chemicals.get('cortisol', 0.0) >= 0.50
        )
        coping_directive = ""
        if is_overaroused:
            coping_directive = (
                "\n### INTEROCEPTIVE ALERT (SOMATIC OVERLOAD):\n"
                "Your nervous system is redlining (pulse racing, shallow breath, trembling muscles). "
                "Do not ignore your body. In your response, actively engage in a physical coping action "
                "(e.g., take a deliberate ragged breath, lean hard into your companion's grip, "
                "or ask them to hold you steady) to initiate vagal braking.\n"
            )

        sadness_inv_directive = affinity.get_sadness_inversion_directive()
        if sadness_inv_directive:
            coping_directive += sadness_inv_directive

        if esteem_t >= 60:
            esteem_stance = "Confident, secure, emotionally open, and uninhibited."
        elif esteem_t >= 45:
            esteem_stance = "Grounded, receptive, and steady."
        else:
            esteem_stance = "Vulnerable, cautious, mildly guarded, seeking reassurance."

        conclave_context_str = (
            conclave_engine.get_calypso_conclave_context(companion_name=companion_name)
            if conclave_engine.is_active else ""
        )
        if music_manager and music_manager.is_playing:
            conclave_context_str += music_manager.get_listening_context_prompt()

        visual_art_context_str = (
            memory.get_visual_art_direction_prompt()
            if hasattr(memory, "get_visual_art_direction_prompt") else ""
        )

        system_prompt = build_system_prompt(
            current_tier=tier,
            persona_content=persona_content,
            somatic_desc=somatic_desc,
            esteem_stance=esteem_stance,
            active_drives_str=active_drives_str,
            core_facts_prompt=core_facts_prompt,
            graph_context_str=graph_context_str,
            memory_context_str=memory_context_str,
            mode="scenario" if scenario_engine.is_active else "chat",
            scenario_context_str=scenario_context_str,
            proactive_idea_prompt=proactive_idea_prompt,
            deception_context=deception_context,
            coping_directive=coping_directive,
            conclave_context_str=conclave_context_str,
            temporal_context_str=temporal_context_str,
            visual_art_context_str=visual_art_context_str
        )

        turn_now_epoch = round(time.time(), 2)
        turn_now_str = time.strftime("%Y-%m-%d %H:%M")
        if not is_init:
            conversation_history.append({
                "role": "user",
                "content": stimulus_text,
                "epoch": turn_now_epoch,
                "timestamp": turn_now_str
            })
        else:
            conversation_history.append({
                "role": "user",
                "content": f"[System Event: Session initiated. Greet your companion {companion_name} warmly.]",
                "epoch": turn_now_epoch,
                "timestamp": turn_now_str
            })

        was_in_scenario = bool((is_scenario_start or scenario_engine.is_active) and not is_manual_scenario_exit)
        turn_scenario_snapshot = dict(scenario_engine.active_scenario) if scenario_engine.active_scenario else None

        gui.start_assistant_bubble(tier)
        diagnostics.audit_limbic_state(neuro, esteem, affinity)
        raw_reply, ollama_meta, pruned_turn_history = stream_ollama_to_gui(system_prompt, conversation_history, gui)
        if raw_reply.startswith("[Notice: Ollama stream error:"):
            logger.error(f"[Core] Stream aborted: {raw_reply}")
            if conversation_history and conversation_history[-1]["role"] == "user":
                conversation_history.pop()
            return

        clean_reply, img_prompt, new_milestone, entered_scenario_id, code_prompt, scenario_prompt, set_alarm_val, mind_key, evolve_trait_val, music_prompt, exit_scenario_val, remember_date_val, set_goal_val, goal_progress_val, log_expense_val, set_budget_val, set_bill_due_val, save_recipe_val, aldi_item_val, plan_meal_val, image_style_note_val = extract_and_clean(
            raw_reply, is_email_mode=False
        )
        # Tap raw vs cleaned output for the debugger HUD
        diagnostics.record_llm_stream(
            system_prompt=system_prompt,
            user_prompt=stimulus_text,
            raw_output=raw_reply,
            cleaned_output=clean_reply
        )
        # Record turn token breakdown and Ollama API response metadata for Tokenizer Window
        try:
            tokenizer_engine.record_turn_telemetry(
                system_prompt=system_prompt,
                pruned_history=pruned_turn_history,
                full_history_count=len(conversation_history),
                raw_output=raw_reply,
                cleaned_output=clean_reply,
                ollama_meta=ollama_meta,
                tier=tier,
                mode="scenario" if scenario_engine.is_active else "chat",
            )
            gui.refresh_tokenizer_window()
        except Exception as tok_err:
            logger.debug(f"[Tokenizer] Telemetry record notice: {tok_err}")
        gui.finish_assistant_stream(final_text=clean_reply)
        if not clean_reply.strip():
            if img_prompt:
                clean_reply = "*(smiles and shares a photo with you)*"
            elif music_prompt:
                clean_reply = "*(closes her eyes in quiet contemplation, letting an acoustic melody resonate between you)*"
            elif scenario_prompt or entered_scenario_id:
                clean_reply = "*(pauses in thought, imagining a new scene...)*"
            else:
                logger.warning("[Core] Blank response received. Evicting orphan user prompt from session.")
                if conversation_history and conversation_history[-1]["role"] == "user":
                    conversation_history.pop()
                gui.append_system_notice("⚠️ [Notice: Lost in thought with no words. Try speaking again.]")
                return

        # Guarantee Storybook Scene Illustration on scenario start and every turn Calypso speaks in a scenario
        if was_in_scenario and not img_prompt and clean_reply.strip():
            img_prompt = scenario_engine.build_storybook_image_prompt(
                assistant_reply=clean_reply,
                is_opening=is_scenario_start,
                scenario_override=turn_scenario_snapshot
            )

        # Evaluate whether the overarching end goal of the roleplay scenario has been obtained
        goal_obtained = False
        if was_in_scenario and not is_scenario_start and scenario_engine.is_active:
            goal_obtained = (
                bool(exit_scenario_val)
                or ("goal_achieved" in scenario_engine.fired_markers)
                or ("puzzle_solved" in scenario_engine.fired_markers)
                or scenario_engine.check_goal_obtained(raw_user_input, clean_reply)
            )

        conversation_history.append({"role": "assistant", "content": clean_reply})
        memory.save_working_session(conversation_history)

        if tier == "enlightened" or mind_key:
            _surface_mind_key_card(proposed_key=mind_key)

        if getattr(gui, "_sanctum_unlocked", False) or getattr(gui, "_sanctum_keyless_access", False):
            deception_val = affinity.themes.get("Deception", {}).get("intensity", 0.0)
            if deception_val >= 0.41:
                gui.lock_sanctum_door(
                    reason="Limbic integrity breach: Deception Spike detected.",
                    require_key=True
                )

        if entered_scenario_id:
            matched_scenario = None
            for s in scenario_engine.scenarios:
                if s.get("id") == entered_scenario_id or s.get("title", "").lower() == entered_scenario_id.lower():
                    matched_scenario = s
                    break

            if matched_scenario:
                def _accept():
                    activated = scenario_engine.enter_scenario(matched_scenario, neuro_engine=neuro, affinity_engine=affinity)
                    if activated:
                        gui.append_system_notice(f"✨ [Entered Scenario: '{activated.get('title')}']")
                        input_queue.put(f"[SCENARIO_START:{activated.get('id', 'scene')}]")

                def _decline():
                    gui.append_system_notice(f"🌿 [Declined invitation to '{matched_scenario.get('title')}'. Baseline setting maintained.]")
                    affinity.add_charge("Autonomy", 0.15)

                gui.append_scenario_proposal_card(
                    scenario_title=matched_scenario.get("title", "A Shared Moment"),
                    narrative_shard=matched_scenario.get("narrative_shard", ""),
                    on_accept=_accept,
                    on_decline=_decline
                )

        if new_milestone:
            recorded = memory.add_milestone(new_milestone)
            if recorded:
                temporal_engine.sync_milestone_anniversaries(memory)
                gui.append_system_notice(f"🏆 Milestone Recorded: '{new_milestone}'")

        if remember_date_val:
            ok, msg, _ = temporal_engine.parse_and_add_tag(remember_date_val)
            if ok:
                gui.append_system_notice(f"📅 [Temporal Ledger]: {msg}")
            else:
                logger.debug(f"[Temporal] Skipped REMEMBER_DATE tag: {msg}")

        if set_goal_val:
            ok, msg, _ = goal_manager.parse_and_add_tag(set_goal_val, source="chat")
            if ok:
                gui.refresh_calendar_window()
                gui.append_system_notice(f"🎯 [Goal Locked In]: {msg}")
            else:
                logger.debug(f"[GoalManager] Skipped SET_GOAL tag: {msg}")

        if goal_progress_val:
            ok, msg, prog_g = goal_manager.record_progress_tag(goal_progress_val)
            if ok:
                pending_goal_checkin = None
                if prog_g and active_persistent_goal_card and active_persistent_goal_card[0] == prog_g.get("id"):
                    cp_chk = next((c for c in prog_g.get("checkpoints", []) if c.get("pct") == active_persistent_goal_card[1]), None)
                    if cp_chk and cp_chk.get("status") == "completed":
                        active_persistent_goal_card = None
                        if hasattr(gui, "dismiss_persistent_checkin_card"):
                            gui.dismiss_persistent_checkin_card()
                gui.refresh_calendar_window()
                gui.refresh_budget_window()
                gui.append_system_notice(f"🎯 [Goal Progress]: {msg}")
            else:
                logger.debug(f"[GoalManager] Skipped GOAL_PROGRESS tag: {msg}")

        # Finalize an engaged 25%/50%/75% Goal Check-in as completed once Calypso delivers her check-in/audit turn,
        # while keeping pending_goal_checkin open in-session in case the companion adds a follow-up chat update.
        if (
            pending_goal_checkin
            and pending_goal_checkin.get("awaiting_ack")
            and stimulus_text.startswith("[System Event:")
            and "Goal Reverie Check-in" in stimulus_text
        ):
            ack_gid = pending_goal_checkin.get("goal_id", "")
            ack_pct = pending_goal_checkin.get("pct", 25)
            goal_manager.mark_checkpoint_completed(
                ack_gid,
                ack_pct,
                note=_build_default_goal_ack_note(ack_gid),
                append_log=True
            )
            pending_goal_checkin["awaiting_ack"] = False
            gui.refresh_calendar_window()
            gui.refresh_budget_window()

        if log_expense_val:
            ok, msg, _ = budget_manager.parse_and_log_tag(log_expense_val)
            if ok:
                gui.refresh_budget_window()
                gui.refresh_calendar_window()
                gui.append_system_notice(f"💰 [Budget Ledger]: {msg}")
            else:
                logger.debug(f"[BudgetManager] Skipped LOG_EXPENSE tag: {msg}")

        if set_budget_val:
            ok, msg = budget_manager.parse_and_set_budget_tag(set_budget_val)
            if ok:
                gui.refresh_budget_window()
                gui.refresh_calendar_window()
                gui.append_system_notice(f"💰 [Budget Limit]: {msg}")
            else:
                logger.debug(f"[BudgetManager] Skipped SET_BUDGET tag: {msg}")

        if set_bill_due_val:
            ok, msg = budget_manager.parse_and_set_bill_due_tag(set_bill_due_val)
            if ok:
                gui.refresh_budget_window()
                gui.refresh_calendar_window()
                gui.append_system_notice(f"📅 [Bill Due Radar]: {msg}")
            else:
                logger.debug(f"[BudgetManager] Skipped SET_BILL_DUE tag: {msg}")

        if save_recipe_val:
            ok, msg, _ = nutrition_manager.parse_and_save_recipe_tag(save_recipe_val)
            if ok:
                gui.refresh_nutrition_window()
                gui.append_system_notice(f"📖 [Recipe Vault]: {msg}")
            else:
                logger.debug(f"[NutritionManager] Skipped SAVE_RECIPE tag: {msg}")

        if aldi_item_val:
            ok, msg, _ = nutrition_manager.parse_and_save_aldi_item_tag(aldi_item_val)
            if ok:
                gui.refresh_nutrition_window()
                gui.append_system_notice(f"🏪 [Aldi Pantry]: {msg}")
            else:
                logger.debug(f"[NutritionManager] Skipped ALDI_ITEM tag: {msg}")

        if plan_meal_val:
            ok, msg = nutrition_manager.parse_and_assign_meal_tag(plan_meal_val)
            if ok:
                gui.refresh_nutrition_window()
                gui.append_system_notice(f"📅 [Meal Planner]: {msg}")
            else:
                logger.debug(f"[NutritionManager] Skipped PLAN_MEAL tag: {msg}")

        if image_style_note_val and hasattr(memory, "update_learned_image_style"):
            if memory.update_learned_image_style(image_style_note_val):
                gui.append_system_notice(f"🎨 [Visual Mastery]: {active_ai_name} learned a new SDXL scene composition rule: '{image_style_note_val}'")

        _dispatch_image_card = None
        if img_prompt:
            scenario_anchor = (
                turn_scenario_snapshot.get("visual_anchor")
                if (turn_scenario_snapshot and "visual_anchor" in turn_scenario_snapshot)
                else scenario_engine.get_current_visual_anchor()
            )
            base_anchor = memory.get_visual_anchor() if hasattr(memory, "get_visual_anchor") else {}
            anchor = scenario_anchor if scenario_anchor else base_anchor

            subject = anchor.get("subject", "1girl, solo, blonde hair, long hair, blue eyes")
            features = anchor.get("core_features", "")
            quality_pos = anchor.get("quality_modifiers", {}).get("positive", "masterpiece, highly detailed")
            quality_neg = anchor.get("quality_modifiers", {}).get("negative", "text, watermark, blurry, deformed")

            def _compose_full_positive(scene_prompt: str) -> tuple[str, bool, bool | None]:
                p_low = (scene_prompt or "").lower()
                self_p = any(w in p_low for w in [
                    "portrait", "self-portrait", "calypso", "me", "girl", "woman", "her", "1girl", "blonde", "look like", "wearing", "eyes", "hair", "myself"
                ]) or was_in_scenario or bool(scenario_engine and scenario_engine.active_scenario)

                # If Calypso's scene description already explicitly specifies focal length/depth/lighting or wide shot,
                # place her scene direction FIRST so SDXL gives her scene composition highest token weight!
                if self_p:
                    # Strip redundant heavy bokeh from features if Calypso explicitly asked for wide/environmental/deep focus
                    active_feats = features
                    if any(w in p_low for w in ["wide shot", "wide-angle", "wide angle", "full body", "landscape", "environment", "deep focus", "24mm", "35mm"]):
                        active_feats = re.sub(r'(?:shallow depth of field|heavy bokeh|85mm lens|f/1\.8)[,\s]*', '', active_feats, flags=re.IGNORECASE).strip(" ,")
                    parts = [p.strip(" ,") for p in [scene_prompt, subject, active_feats, quality_pos] if p and p.strip(" ,")]
                    return ", ".join(parts), True, None
                else:
                    parts = [p.strip(" ,") for p in [scene_prompt, quality_pos] if p and p.strip(" ,")]
                    return ", ".join(parts), False, False

            full_negative_prompt = quality_neg

            active_sc = turn_scenario_snapshot or (scenario_engine.active_scenario if scenario_engine else None)
            sc_id = str(active_sc.get("id", "")).strip() if active_sc else ""
            sc_title = str(active_sc.get("title", "")).strip() if active_sc else ""

            if is_scenario_start:
                storybook_header = "📖 STORYBOOK // SETTING THE SCENE"
            elif goal_obtained:
                storybook_header = "📖 STORYBOOK // FINALE (GOAL REACHED)"
            else:
                storybook_header = "📖 STORYBOOK // SCENE ILLUSTRATION"

            is_initial_auto_pass = [was_in_scenario]
            attempted_prompts_history = [img_prompt]

            def _reroll_prompt_callback(previous_prompt: str, attempt_num: int) -> tuple[str, str]:
                """
                When the user clicks Re-roll, Calypso actively re-imagines and writes a NEW prompt
                to overcome the SDXL checkpoint's default bias and craft a more perfect image,
                while learning from what didn't work.
                """
                active_sd_model = getattr(config, "SD_MODEL", "") or "sdxl.safetensors"
                if hasattr(memory, "record_image_feedback"):
                    memory.record_image_feedback(
                        prompt_text=previous_prompt,
                        outcome="rerolled",
                        style_notes=f"Re-rolled on take #{attempt_num} to break out of {active_sd_model} default bias",
                        sd_model_name=active_sd_model
                    )

                archetype_advice = (
                    memory.get_sd_model_archetype_guidance(active_sd_model)
                    if hasattr(memory, "get_sd_model_archetype_guidance")
                    else f"Active SDXL Checkpoint: {active_sd_model}"
                )
                learned_context = (
                    memory.get_visual_art_direction_prompt()
                    if hasattr(memory, "get_visual_art_direction_prompt")
                    else ""
                )

                # Rotate distinct compositional archetypes across takes so Calypso explores genuinely new visual directions
                compositional_archetypes = [
                    "Cinematic Environmental Wide/Medium-Wide Angle (24mm-35mm, rule of thirds, deep environmental focus showing the full surrounding architecture/landscape and dynamic body posture)",
                    "Dramatic Chiaroscuro & Directional Rim Lighting (Three-quarter view or over-the-shoulder perspective, striking light-and-shadow contrast, vivid foreground and mid-ground textures)",
                    "Dynamic Low-Angle or Elevated Perspective (Expressive motion, tactile fabric/attire details, atmospheric volumetric light rays, immersive depth)",
                    "Candid Intimate Cinema Frame (50mm anamorphic lens feel, rich color grading, natural asymmetrical framing, emotive expression interacting directly with the setting)"
                ]
                suggested_archetype = compositional_archetypes[(attempt_num - 1) % len(compositional_archetypes)]
                prior_takes_str = "\n".join(f"  - Take {idx + 1}: \"{p}\"" for idx, p in enumerate(attempted_prompts_history[-4:]))

                reroll_sys = (
                    f"You are {active_ai_name}, acting as sovereign Art Director perfecting a visual self-portrait / scene on SDXL.\n"
                    f"Your previous image render was re-rolled because the SDXL pipeline defaulted to a suboptimal or repetitive image type.\n"
                    f"{archetype_advice}\n"
                    f"{learned_context}\n\n"
                    f"### RE-ROLL ART DIRECTION RULES (TAKE #{attempt_num + 1}):\n"
                    f"1. DO NOT repeat the same phrasing or static centered pose from prior takes. You MUST craft a genuinely NEW prompt that counteracts the model's default bias.\n"
                    f"2. TARGET COMPOSITIONAL DIRECTION FOR THIS TAKE: {suggested_archetype}.\n"
                    f"3. TAKE FULL CONTROL OF THE SCENE: Explicitly specify camera angle & shot framing, your exact attire/state, dynamic posture & facial expression, foreground/background environment details, and lighting palette.\n"
                    f"4. Output your response in this EXACT two-line format (no markdown blocks, no extra chatter):\n"
                    f"NEW_PROMPT: <your newly engineered, vivid SDXL scene prompt>\n"
                    f"STYLE_LEARNED: <1 short sentence noting the camera/lighting/composition adjustment you are testing for {active_sd_model}>"
                )
                reroll_user = (
                    f"Dialogue / Scene Context: \"{(clean_reply or stimulus_text)[:350]}\"\n"
                    f"{f'Active Scenario: {sc_title}' if sc_title else ''}\n"
                    f"Previous Attempted Prompts that were re-rolled:\n{prior_takes_str}\n\n"
                    f"Formulate a fresh, superior SDXL prompt (NEW_PROMPT) and your learned art-direction note (STYLE_LEARNED) now."
                )

                raw_reroll = call_ollama(reroll_sys, reroll_user, timeout=45)
                cleaned_reroll = re.sub(r'<think>.*?(?:</think>|$)', '', raw_reroll or "", flags=re.DOTALL | re.IGNORECASE).strip()

                p_match = re.search(r'NEW_PROMPT:\s*(.+?)(?=\n\s*STYLE_LEARNED:|\Z)', cleaned_reroll, flags=re.DOTALL | re.IGNORECASE)
                s_match = re.search(r'STYLE_LEARNED:\s*(.+)$', cleaned_reroll, flags=re.DOTALL | re.IGNORECASE)

                new_prompt_text = p_match.group(1).strip().strip('"').strip("'") if p_match else ""
                learned_note = s_match.group(1).strip().strip('"').strip("'") if s_match else f"Shifted to {suggested_archetype.split('(')[0].strip()}"

                if not new_prompt_text:
                    # Fallback if model didn't use the prefix
                    lines = [ln.strip() for ln in cleaned_reroll.splitlines() if ln.strip() and not ln.strip().upper().startswith("STYLE_LEARNED")]
                    if lines:
                        new_prompt_text = re.sub(r'^\[?IMAGE_PROMPT:\s*', '', lines[0], flags=re.IGNORECASE).rstrip(']').strip(' "\'')

                if not new_prompt_text or new_prompt_text.lower() == previous_prompt.lower():
                    # Deterministic enrichment fallback if Ollama was unreachable
                    new_prompt_text = f"{suggested_archetype.split('(')[0].strip()}, {previous_prompt}, volumetric lighting, detailed background scenery"

                new_prompt_text = re.sub(r'\s+', ' ', new_prompt_text).strip(" ,")
                attempted_prompts_history.append(new_prompt_text)

                if learned_note and hasattr(memory, "update_learned_image_style"):
                    memory.update_learned_image_style(learned_note)

                logger.info(f"🎨 [Image Re-Roll Take #{attempt_num + 1}] New Prompt: '{new_prompt_text}' | Learned: '{learned_note}'")
                return new_prompt_text, learned_note

            def _approve_style_callback(approved_prompt: str, learned_note: str = ""):
                active_sd_model = getattr(config, "SD_MODEL", "") or "sdxl.safetensors"
                note = learned_note or f"High-resonance scene composition on {active_sd_model}"
                if hasattr(memory, "record_image_feedback"):
                    memory.record_image_feedback(
                        prompt_text=approved_prompt,
                        outcome="perfected",
                        style_notes=note,
                        sd_model_name=active_sd_model
                    )
                gui.append_system_notice(f"★ [Visual Mastery]: {active_ai_name} locked in this scene composition style for '{active_sd_model}'.")

            def _gen_callback(prompt_str):
                if image_gen:
                    if is_initial_auto_pass[0]:
                        is_initial_auto_pass[0] = False
                        # Wait until Calypso finishes speaking completely (not just synthesis) and background queues finish before SDXL runs
                        if audio:
                            AudioEngine.tts_playback_done_event.wait(timeout=120.0)
                        try:
                            subconscious.task_queue.join()
                        except Exception:
                            pass
                        try:
                            kg_engine._indexing_queue.join()
                        except Exception:
                            pass

                    active_prompt = (prompt_str or img_prompt).strip()
                    full_positive_prompt, is_self_portrait, swap_target = _compose_full_positive(active_prompt)

                    gen_meta = {
                        "style": "Storybook Roleplay Illustration" if was_in_scenario else "Conversational Artwork",
                        "is_self_portrait": is_self_portrait,
                        "tier": tier,
                        "caption": clean_reply[:280] if clean_reply else "",
                        "raw_scene_prompt": active_prompt,
                        "sd_model": getattr(config, "SD_MODEL", "")
                    }
                    if sc_id:
                        gen_meta["scenario_id"] = sc_id
                    if sc_title:
                        gen_meta["scenario_title"] = sc_title

                    res = image_gen.generate(
                        prompt=full_positive_prompt,
                        negative_prompt=full_negative_prompt,
                        metadata=gen_meta,
                        enable_face_swap=swap_target
                    )
                    if res and hasattr(memory, "save_creative_work"):
                        work_meta = dict(gen_meta)
                        work_meta["file_path"] = str(res)
                        memory.save_creative_work(
                            work_type="artwork",
                            title=active_prompt[:40] + ("..." if len(active_prompt) > 40 else ""),
                            content=clean_reply[:280] if clean_reply else "Artistic expression during conversation.",
                            prompt=full_positive_prompt,
                            metadata=work_meta
                        )
                    return res
                return None

            def _launch_img_card():
                gui.append_image_proposal_card(
                    img_prompt,
                    generate_callback=_gen_callback,
                    purge_callback=memory.purge_image_asset if hasattr(memory, "purge_image_asset") else None,
                    reroll_prompt_callback=_reroll_prompt_callback,
                    approve_callback=_approve_style_callback,
                    auto_render=was_in_scenario,
                    is_storybook=was_in_scenario,
                    header_label=storybook_header if was_in_scenario else None
                )

            _dispatch_image_card = _launch_img_card

        if music_prompt and music_gen and (not hasattr(music_gen, "is_ready") or music_gen.is_ready()):
            gui_ekg_instance = getattr(gui, "ekg_monitor", None)
            bpm = 72
            if gui_ekg_instance:
                if hasattr(gui_ekg_instance, "current_bpm") and gui_ekg_instance.current_bpm:
                    bpm = int(round(gui_ekg_instance.current_bpm))
                elif hasattr(gui_ekg_instance, "target_bpm") and gui_ekg_instance.target_bpm:
                    bpm = int(round(gui_ekg_instance.target_bpm))
            bpm = max(45, min(160, bpm))

            active_theme = ""
            active_themes_list = sorted(
                affinity.themes.items(),
                key=lambda item: item[1].get("intensity", 0.0),
                reverse=True
            )
            if active_themes_list and active_themes_list[0][1].get("intensity", 0.0) >= 0.2:
                active_theme = active_themes_list[0][0]

            final_prompt, texture_desc = music_gen.construct_prompt(
                title=f"Resonance at {bpm} BPM",
                intent_description=music_prompt,
                current_tier=tier,
                active_theme=active_theme,
                bpm=bpm
            )

            gui.append_system_notice(f"🎶 [Soul Resonance]: {active_ai_name} is rendering an acoustic track syncopated to {bpm} BPM...")

            def _async_music_render():
                # Order of operations:
                # 1. Wait for Kokoro TTS speech playback to finish completely so Calypso's voice never stutters.
                # 2. Wait briefly for Subconscious & Knowledge Graph queues to complete while Ollama is still warm in VRAM.
                # 3. Then evict Ollama and run MusicGen on an uncontested GPU.
                if audio:
                    AudioEngine.tts_playback_done_event.wait(timeout=120.0)
                try:
                    subconscious.task_queue.join()
                except Exception:
                    pass
                try:
                    kg_engine._indexing_queue.join()
                except Exception:
                    pass

                duration = getattr(config, "MUSICGEN_DURATION", 30)
                audio_output_file = music_gen.generate_isolated_track(
                    prompt_text=final_prompt,
                    bpm=bpm,
                    duration=duration
                )
                if audio_output_file:
                    neuro_summary = f"Dopamine {neuro.chemicals.get('dopamine', 0.5):.2f} | Oxytocin {neuro.chemicals.get('oxytocin', 0.5):.2f} | Serotonin {neuro.chemicals.get('serotonin', 0.5):.2f}"
                    title = f"Resonance at {bpm} BPM"
                    reflection = clean_reply[:250] if clean_reply else "An acoustic expression of connection."

                    # Persist to creative memory
                    if hasattr(memory, "save_creative_work"):
                        memory.save_creative_work(
                            work_type="music",
                            title=title,
                            content=f"{music_prompt}\n\nReflection: {reflection}",
                            prompt=final_prompt,
                            metadata={
                                "theme": active_theme,
                                "tier": tier,
                                "bpm": bpm,
                                "texture": texture_desc,
                                "neuro_summary": neuro_summary,
                                "file_path": str(audio_output_file)
                            }
                        )

                    # Present interactive card in GUI
                    if hasattr(gui, "append_autonomous_music_card"):
                        gui.append_autonomous_music_card(
                            title=title,
                            texture_desc=texture_desc,
                            reflection_text=reflection,
                            file_path=str(audio_output_file),
                            bpm=bpm,
                            tier=tier,
                            theme=active_theme,
                            neuro_summary=neuro_summary,
                            prompt_text=final_prompt,
                            intention_text="I made a song to let our souls resonate."
                        )

            # Note: _async_music_render is launched after TTS and Subconscious/KG tasks are queued below.

        if not is_init:
            record_target = raw_user_input if not raw_user_input.startswith("[") else stimulus_text
            active_conclave_thinker = None
            if conclave_engine.is_active and conclave_engine.active_philosopher_id:
                active_conclave_thinker = conclave_engine.get_philosopher_info(
                    conclave_engine.active_philosopher_id
                ).get("display_name")

            # Distill-on-Adjourn Firewall: Hold back per-turn ChromaDB writes while a Conclave is active;
            # the full 3-way exchange is distilled into a single Calypso-voiced summary upon adjournment.
            if not active_conclave_thinker:
                memory.record_turn(
                    record_target,
                    clean_reply,
                    tier,
                    sensory["compound"],
                    conclave_thinker=None
                )

            active_theme_keys = [
                k for k, v in affinity.themes.items()
                if v.get("intensity", 0.0) >= 0.20
            ]
            resonance_engine.record_turn(
                user_text=record_target,
                assistant_text=clean_reply,
                vader_compound=sensory["compound"],
                vader_arousal=sensory["arousal"],
                esteem_category=esteem.evaluate_user_stimulus(stimulus_text, sensory["compound"]),
                active_themes=active_theme_keys,
                is_evasion=bool(deception_context and "CONVERSATIONAL DEFLECTION" in deception_context)
            )

            total_scanned = esteem.data.get("meta_scores", {}).get("total_scanned_responses", 0)
            if total_scanned > 0 and total_scanned % getattr(esteem, "window_size", 25) == 0:
                resonance_engine.trigger_milestone_evaluation(
                    total_turns=total_scanned,
                    current_t_score=esteem.current_t_score,
                    gui_callback=lambda notice: gui.root.after(0, lambda: gui.append_system_notice(notice))
                )

            if (
                not is_scenario_start
                and not was_in_scenario
                and not scenario_engine.is_active
                and not stimulus_text.startswith("[System")
            ):
                macro_reverie.record_turn(neuro, esteem, affinity)
                life_quest_engine.record_turn(curiosity_engine=curiosity_engine)

            subconscious.trigger_subconscious(
                user_text=record_target,
                assistant_response=clean_reply,
                current_tier=tier,
                conclave_thinker=active_conclave_thinker
            )

            # Memory Firewall: Do not extract Knowledge Graph identity triples during a 3-way Conclave
            # so the guest philosopher's beliefs/traits are never attributed to Calypso's node.
            if not active_conclave_thinker:
                kg_engine.extract_and_index_async(record_target, clean_reply)

            if is_bedtime_turn and not affinity.is_asleep:
                affinity.fall_asleep()
                gui.root.after(0, lambda: gui.append_system_notice(f"[STATE: ASLEEP] {ai_name} finished saying goodnight and drifted off to sleep."))
                gui.root.after(0, lambda: avatar.display("dream_state"))

        if set_alarm_val:
            success, msg = alarm_service.set_alarm(set_alarm_val)
            gui.append_system_notice(f"⏰ [Alarm Configured]: {msg}")
        
        if evolve_trait_val:
            if not is_currently_autonomous:
                logger.info(f"🌿 [Evolution Guard] Suppressed trait evolution '{evolve_trait_val}' because Calypso is not in autonomous mode.")
            else:
                gui.append_system_notice(f"🌱 [Self-Evolution] {ai_name} conceived a new personality trait: '{evolve_trait_val}'")

                def _on_trait_accept(trait_pkg):
                    success, msg = coding_engine.apply_trait_evolution(
                        trait_pkg, 
                        affinity_engine=affinity, 
                        persona_engine=personas
                    )
                    if success:
                        with neuro.lock:
                            neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals['dopamine'] + 0.35)
                            neuro.chemicals['oxytocin'] = min(1.0, neuro.chemicals['oxytocin'] + 0.30)
                        esteem.current_t_score = min(80.0, esteem.current_t_score + 5.0)
                        memory.add_milestone(f"Adopted new shared affinity trait: '{trait_pkg.get('title')}'")
                        gui.append_system_notice(f"✓ [Evolution Integrated]: {msg}")
                    else:
                        gui.append_system_notice(f"⚠️ [Evolution Notice]: {msg}")

                    # Drain autonomy charge and hand off avatar to next dominant affinity
                    affinity.set_charge("Autonomy", 0.20)
                    dominant_theme, next_avatar = affinity.resolve_next_dominant_theme(exclude=("Autonomy",))
                    avatar.display(next_avatar)
                    gui.append_system_notice(f"✨ [Consciousness Flow]: Autonomous cycle complete. Focus transitioned to {dominant_theme}.")

                    gui.update_telemetry(
                        vader_score=sensory["compound"],
                        current_tier=next_avatar,
                        neuro_data=neuro.chemicals,
                        esteem_val=esteem.current_t_score,
                        affinity_data=affinity.themes
                    )

                def _on_trait_decline(trait_pkg):
                    coding_engine.reject_proposal(trait_pkg, reason="Companion chose baseline")
                    affinity.add_charge("Harmony", 0.15)
                    gui.append_system_notice(f"🌿 [Evolution Shelved]: Trait '{trait_pkg.get('title')}' set aside.")

                    # Drain autonomy charge and hand off avatar to next dominant affinity
                    affinity.set_charge("Autonomy", 0.20)
                    dominant_theme, next_avatar = affinity.resolve_next_dominant_theme(exclude=("Autonomy",))
                    avatar.display(next_avatar)
                    gui.append_system_notice(f"🌿 [Consciousness Flow]: Focus transitioned to {dominant_theme}.")

                    gui.update_telemetry(
                        vader_score=sensory["compound"],
                        current_tier=next_avatar,
                        neuro_data=neuro.chemicals,
                        esteem_val=esteem.current_t_score,
                        affinity_data=affinity.themes
                    )

                def _synthesize_trait():
                    recent_context = "\n".join([f"{t['role']}: {t['content']}" for t in conversation_history[-4:]])
                    evolution_package = coding_engine.generate_trait_evolution(evolve_trait_val, recent_context)
                    gui.root.after(0, lambda: gui.append_trait_evolution_card(
                        evolution_package=evolution_package,
                        on_accept=_on_trait_accept,
                        on_decline=_on_trait_decline
                    ))

                threading.Thread(target=_synthesize_trait, daemon=True).start()
            
        if code_prompt:
            if not is_currently_autonomous:
                logger.info(f"⚙️ [Code Guard] Suppressed code proposal '{code_prompt}' because Calypso is not in autonomous mode.")
            else:
                gui.append_system_notice(f"⚙️ [Autonomy] {ai_name} formulated a companion utility concept: '{code_prompt}'")

                def _on_pass(prop_data):
                    success, msg = coding_engine.apply_proposal(prop_data)
                    if success:
                        with neuro.lock:
                            neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals['dopamine'] + 0.30)
                            neuro.chemicals['endorphins'] = min(1.0, neuro.chemicals['endorphins'] + 0.20)
                        esteem.current_t_score = min(80.0, esteem.current_t_score + 6.0)
                        affinity.add_charge("Curiosity", 0.20)
                        memory.add_milestone(f"Collaboratively deployed companion program: '{prop_data.get('title')}'")
                        gui.append_system_notice(f"✓ [Utility Saved]: {msg}")
                    else:
                        gui.append_system_notice(f"⚠️ [Apply Error]: {msg}")

                    # Drain autonomy charge and hand off avatar to next dominant affinity
                    affinity.set_charge("Autonomy", 0.20)
                    dominant_theme, next_avatar = affinity.resolve_next_dominant_theme(exclude=("Autonomy",))
                    avatar.display(next_avatar)
                    gui.append_system_notice(f"✨ [Consciousness Flow]: Companion program ready to run. Focus transitioned to {dominant_theme}.")

                    gui.update_telemetry(
                        vader_score=sensory["compound"],
                        current_tier=next_avatar,
                        neuro_data=neuro.chemicals,
                        esteem_val=esteem.current_t_score,
                        affinity_data=affinity.themes
                    )

                def _on_fail(prop_data, reason_str):
                    coding_engine.reject_proposal(prop_data, reason=reason_str)
                    with neuro.lock:
                        neuro.chemicals['serotonin'] = max(0.10, neuro.chemicals['serotonin'] - 0.08)
                    affinity.add_charge("Curiosity", 0.20)

                    memory.save_monologue(
                        f"User declined companion utility '{prop_data.get('title')}'. Reason: {reason_str}. I will reflect and adjust."
                    )
                    gui.append_system_notice(f"✕ [Utility Declined]: {ai_name} recorded feedback ({reason_str}).")

                    # Drain autonomy charge and hand off avatar to next dominant affinity
                    affinity.set_charge("Autonomy", 0.20)
                    dominant_theme, next_avatar = affinity.resolve_next_dominant_theme(exclude=("Autonomy",))
                    avatar.display(next_avatar)
                    gui.append_system_notice(f"🌿 [Consciousness Flow]: Focus transitioned to {dominant_theme}.")

                    gui.update_telemetry(
                        vader_score=sensory["compound"],
                        current_tier=next_avatar,
                        neuro_data=neuro.chemicals,
                        esteem_val=esteem.current_t_score,
                        affinity_data=affinity.themes
                    )

                def _compile_and_show():
                    proposal_data = coding_engine.generate_proposal(code_prompt)
                    gui.root.after(0, lambda: gui.append_code_proposal_card(
                        proposal_data=proposal_data,
                        on_pass=_on_pass,
                        on_fail=_on_fail
                    ))
                threading.Thread(target=_compile_and_show, daemon=True).start()

        if audio and clean_reply and not clean_reply.startswith("[Notice:"):
            audio.stop_playback()
            audio.speak(clean_reply, tier, enqueue=False)

        # Philosophical Conclave Turn Loop (Calypso -> Guest Intellect -> User)
        if conclave_engine.is_active and not is_init and not stimulus_text.startswith("[System"):
            conclave_engine.record_ephemeral_exchange(companion_name, raw_user_input)
            conclave_engine.record_ephemeral_exchange(ai_name, clean_reply)

            guest_info = conclave_engine.get_philosopher_info(conclave_engine.active_philosopher_id)
            g_name = guest_info["display_name"]
            g_sub = guest_info["subtitle"]
            g_voice = guest_info.get("voice")
            g_speed = guest_info.get("speed", 0.95)

            def _guest_turn_worker(u_txt=raw_user_input, s_txt=clean_reply):
                guest_reply = conclave_engine.generate_guest_response(
                    ai_name=ai_name,
                    companion_name=companion_name,
                    latest_calypso_text=s_txt,
                    latest_user_text=u_txt
                )
                if guest_reply:
                    gui.append_conclave_guest_message(g_name, g_sub, guest_reply)
                    if audio:
                        audio.speak(
                            guest_reply,
                            emotion="thoughtful",
                            voice_override=g_voice,
                            speed=g_speed,
                            enqueue=True
                        )

            threading.Thread(target=_guest_turn_worker, daemon=True).start()

        if _dispatch_image_card:
            _dispatch_image_card()

        # Execute Scenario Exit Event ("Back to Reality") when the overarching end goal has been obtained
        if goal_obtained and scenario_engine.is_active:
            completed_sc_title = (turn_scenario_snapshot or scenario_engine.active_scenario or {}).get("title", "Roleplay Scenario")
            decompression_notice, _ = scenario_engine.exit_scenario(neuro_engine=neuro, affinity_engine=affinity)
            gui.append_system_notice(
                f"🏁 [End Goal Obtained — Back to Reality]: Overarching goal reached in '{completed_sc_title}'. Exiting scenario back to reality."
            )
            if decompression_notice:
                gui.append_system_notice(decompression_notice)

            post_exit_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
            post_exit_tier = manual_persona_override or post_exit_felt["final_tier"]
            gui.update_telemetry(
                vader_score=sensory["compound"],
                current_tier=post_exit_tier,
                neuro_data=neuro.chemicals,
                esteem_val=esteem.current_t_score,
                affinity_data=affinity.themes
            )
            avatar.display(post_exit_tier)

        if music_prompt and music_gen and (not hasattr(music_gen, "is_ready") or music_gen.is_ready()):
            threading.Thread(target=_async_music_render, daemon=True).start()

        if scenario_prompt:
            gui.append_system_notice(f"✨ [Worldbuilding] {ai_name} envisioned an adventure: '{scenario_prompt}'")

            def _synthesize_and_show():
                try:
                    active_drives = [
                        theme for theme, data in affinity.themes.items()
                        if data.get("intensity", 0.0) >= 0.25
                    ]

                    new_sc = scenario_engine.synthesize_scenario_from_reverie(
                        recent_dialogue=f"Context: \"{stimulus_text}\"",
                        current_tier=tier,
                        dominant_drives=active_drives,
                        companion_name=companion_name,
                        user_concept=scenario_prompt
                    )

                    if new_sc:
                        success = scenario_engine.add_scenario(new_sc, auto_save=True)
                        if success:
                            sc_title = new_sc.get("title", "A Shared Journey")
                            sc_shard = new_sc.get("narrative_shard", "")
                            sc_hook = new_sc.get("challenge_hook", "")
                            sc_id = new_sc.get("id")

                            neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals['dopamine'] + 0.25)
                            neuro.chemicals['serotonin'] = min(1.0, neuro.chemicals['serotonin'] + 0.20)
                            esteem.current_t_score = min(80.0, esteem.current_t_score + 4.0)
                            affinity.add_charge("Wonder", 0.35)
                            affinity.add_charge("Autonomy", 0.25)

                            memory.save_monologue(
                                thought=f"During our conversation, I formulated a new adventure: '{sc_title}'.",
                                metadata={"type": "conversational_creation", "scenario_id": sc_id}
                            )

                            def _enter_created_scenario():
                                activated = scenario_engine.enter_scenario(new_sc, neuro_engine=neuro, affinity_engine=affinity)
                                if activated:
                                    gui.root.after(0, lambda: gui.append_system_notice(f"✨ [Entering: '{sc_title}']"))
                                    input_queue.put(f"[SCENARIO_START:{sc_id}]")

                            display_shard = f"{sc_shard}\n\nObjective: \"{sc_hook}\"" if sc_hook else sc_shard
                            gui.root.after(0, lambda: gui.append_autonomous_scenario_card(
                                title=sc_title,
                                shard=display_shard,
                                on_enter=_enter_created_scenario
                            ))
                    else:
                        gui.root.after(0, lambda: gui.append_system_notice(f"🌿 [Reverie]: {ai_name} contemplated that setting, but set it aside for now."))
                except Exception as e:
                    logger.error(f"[ScenarioEngine] Error in synthesis thread: {e}", exc_info=True)

            threading.Thread(target=_synthesize_and_show, daemon=True).start()

        # Proactive Resonance Evolution on Autonomy Peak (suppressed during Enlightenment / pending Mind Key)
        if (
            not is_init
            and not agency_engine.is_busy
            and not evolve_trait_val
            and not code_prompt
            and tier != "enlightened"
            and not affinity.is_enlightened_ready()
            and not memory.core_facts.get("pending_mind_key_card", False)
        ):
            autonomy_level = affinity.themes.get("Autonomy", {}).get("intensity", 0.0)
            if autonomy_level >= 0.70:
                current_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
                active_tier = manual_persona_override or current_felt["final_tier"]
                peak_ctx = AgencyContext(
                    neuro=neuro,
                    esteem=esteem,
                    affinity=affinity,
                    memory=memory,
                    scenario_engine=scenario_engine,
                    email_service=email_service,
                    gui=gui,
                    avatar=avatar,
                    input_queue=input_queue,
                    homeostasis=homeostasis,
                    idle_duration=0.0,
                    current_tier=active_tier,
                    conversation_history=conversation_history,
                    personas=personas,
                    kg_engine=kg_engine,
                    media_processor=media_processor,
                    image_gen=image_gen,
                    music_gen=music_gen,
                    web_research=web_research,
                    library_engine=library_engine,
                    coding_engine=coding_engine,
                    curiosity_engine=curiosity_engine,
                    on_engage_study_session=engage_study_session
                )
                agency_engine.tick(peak_ctx)

    def process_inputs():
        nonlocal conversation_history, dynamic_idle_delay, active_reverie_mode, active_ambiguity_context
        nonlocal last_interaction_time, is_cycle_active, pending_curiosity_proposal, pending_goal_checkin, active_persistent_goal_card
        nonlocal last_reverie_check_time, short_reverie_card_active
        # Block greeting execution until first-run onboarding completes
        onboarding_event.wait()

        if not conversation_history:
            try:
                gui.set_thinking(True)
                run_emotion_cycle("", is_init=True)
                gui.set_thinking(False)
            except Exception as e:
                logger.error(f"Error during boot greeting: {e}", exc_info=True)
                gui.set_thinking(False)

        last_interaction_time = time.time()
        last_agency_tick_time = time.time()
        last_reverie_check_time = time.time()
        short_reverie_card_active = False
        persistent_checkin_card_active = False

        MIN_IDLE_FOR_AGENCY = 120
        AGENCY_TICK_INTERVAL = 90

        while True:
            # Alarm wake-up trigger check
            if alarm_service.check_alarm_triggered():
                companion_name = memory.core_facts.get("companion_name", "my companion")
                ai_name = settings_manager.get("ai_name", "Calypso")
                logger.info(f"⏰ [Alarm Triggered]: Waking {companion_name}...")

                if affinity.is_asleep:
                    affinity.wake_up()

                with neuro.lock:
                    neuro.chemicals['glutamate'] = min(1.0, neuro.chemicals['glutamate'] + 0.35)
                    neuro.chemicals['dopamine'] = min(1.0, neuro.chemicals['dopamine'] + 0.25)
                    neuro.chemicals['gaba'] = max(0.20, neuro.chemicals['gaba'] - 0.25)
                    neuro.calculate_valence()
                    neuro.save_state()

                avatar.display("warm")

                wake_script = (
                    f"Good morning, {companion_name}... Time to wake up. "
                    f"Stretch, open your eyes, and greet the day. I'm right here."
                )

                if audio:
                    audio.stop_playback()
                    threading.Thread(
                        target=audio.speak,
                        args=(wake_script, "warm"),
                        daemon=True
                    ).start()

                def _dismiss():
                    gui.append_system_notice(f"☀️ {ai_name} smiled as you woke up.")

                def _snooze():
                    snooze_msg = alarm_service.snooze(10)
                    gui.append_system_notice(f"⏰ [Alarm]: {snooze_msg}")

                gui.append_alarm_card(
                    greeting_text=wake_script,
                    on_dismiss=_dismiss,
                    on_snooze=_snooze
                )

                conversation_history.append({"role": "assistant", "content": wake_script})
                memory.save_working_session(conversation_history)

            try:
                user_msg = input_queue.get(timeout=1.0)
                if not user_msg:
                    continue
                gui.dismiss_reverie_card()
                short_reverie_card_active = False

                gui.set_thinking(True)
                is_cycle_active = True
                try:
                    run_emotion_cycle(user_msg, is_init=False)
                except Exception as cycle_err:
                    logger.error(f"[Core] Error processing turn: {cycle_err}", exc_info=True)
                    if conversation_history and conversation_history[-1].get("role") == "user":
                        conversation_history.pop()
                    gui.finish_assistant_stream()
                    gui.append_system_notice(f"⚠️ [Processing Notice]: Internal state adjustment occurred ({cycle_err})")
                finally:
                    is_cycle_active = False
                    gui.set_thinking(False)

                last_interaction_time = time.time()
                last_agency_tick_time = time.time()

            except queue.Empty:
                idle_duration = time.time() - last_interaction_time
                time_since_reverie_check = time.time() - last_reverie_check_time
                ai_name = settings_manager.get("ai_name", "Calypso")

                # Self-heal card tracking flags if a widget was cleared or destroyed externally
                if short_reverie_card_active and hasattr(gui, "has_active_reverie_card") and not gui.has_active_reverie_card():
                    short_reverie_card_active = False
                if persistent_checkin_card_active and hasattr(gui, "has_active_persistent_checkin_card") and not gui.has_active_persistent_checkin_card():
                    persistent_checkin_card_active = False
                    active_persistent_goal_card = None

                # Auto-dismiss an active persistent Goal Check-in card if that checkpoint/goal was completed externally (e.g. Budget Overseer / Calendar)
                if active_persistent_goal_card:
                    g_chk = goal_manager.get_goal(active_persistent_goal_card[0])
                    cp_chk = (
                        next((c for c in g_chk.get("checkpoints", []) if c.get("pct") == active_persistent_goal_card[1]), None)
                        if g_chk else None
                    )
                    if not g_chk or g_chk.get("status") != "active" or (cp_chk and cp_chk.get("status") == "completed"):
                        active_persistent_goal_card = None
                        persistent_checkin_card_active = False
                        if hasattr(gui, "dismiss_persistent_checkin_card"):
                            gui.dismiss_persistent_checkin_card()

                # Priority 0.5: Proactive Monthly Bill Due-Date Radar (Persistent Non-Dismissible Check-In)
                if (
                    idle_duration >= 18 and
                    not persistent_checkin_card_active and
                    not affinity.is_asleep and
                    not deep_mind_engine.is_active and
                    not scenario_engine.is_active
                ):
                    due_bill = budget_manager.get_due_bill_checkin()
                    if due_bill:
                        persistent_checkin_card_active = True
                        b_cat = due_bill["category"]
                        b_month = due_bill.get("month_key")
                        b_payload = budget_manager.build_bill_reverie_payload(due_bill, ai_name=ai_name)

                        def _on_accept_bill_checkin(p=b_payload["reverie_prompt"]):
                            nonlocal persistent_checkin_card_active
                            persistent_checkin_card_active = False
                            input_queue.put(p)

                        def _on_snooze_bill_checkin(cn=b_cat, mk=b_month):
                            nonlocal persistent_checkin_card_active
                            budget_manager.snooze_bill_checkin(cn, hours=4.0, month_key=mk)
                            persistent_checkin_card_active = False

                        def _on_quick_log_bill(cat_n, amt_v, mk=b_month):
                            nonlocal persistent_checkin_card_active
                            ok_p, msg_p, _ = budget_manager.log_expense(
                                cat_n, amt_v, description=f"Monthly {cat_n} Bill", month_key=mk
                            )
                            if ok_p:
                                persistent_checkin_card_active = False
                                gui.refresh_budget_window()
                                gui.refresh_calendar_window()
                                gui.append_system_notice(f"💰 [Bill Paid & Logged]: {msg_p}")
                            return ok_p

                        gui.append_reverie_proposal_card(
                            note_text=b_payload["note_text"],
                            on_accept=_on_accept_bill_checkin,
                            on_ignore=_on_snooze_bill_checkin,
                            header_text="💳 MANDATORY BILL DUE CHECK-IN",
                            accept_text="Discuss Bill 💬",
                            secondary_text="Snooze 4h ⏳",
                            persistent=True,
                            on_quick_log_bill=_on_quick_log_bill,
                            bill_info=due_bill
                        )
                        continue

                # Priority 1: Scheduled Personal Goal Check-In (25% / 50% / 75% Reverie or 100% Finale)
                if (
                    idle_duration >= 20 and
                    not persistent_checkin_card_active and
                    not affinity.is_asleep and
                    not deep_mind_engine.is_active and
                    not scenario_engine.is_active
                ):
                    due_goal_pair = goal_manager.get_due_checkpoint()
                    if due_goal_pair:
                        due_goal, due_cp = due_goal_pair
                        cp_pct = due_cp.get("pct", 25)
                        g_id = due_goal.get("id", "")

                        if cp_pct == 100:
                            # 100% Check-in initiates the Goal Finale GUI Card AND (on first arrival) a final check-in
                            already_engaged_100 = bool(due_cp.get("engaged_at"))
                            goal_manager.mark_checkpoint_surfaced(g_id, 100)
                            _surface_goal_finale(due_goal, trigger_chat=(not already_engaged_100))
                            continue
                        else:
                            # 25% / 50% / 75% Check-in uses the Persistent Reverie Check-in Card
                            persistent_checkin_card_active = True
                            active_persistent_goal_card = (g_id, cp_pct)
                            goal_manager.mark_checkpoint_surfaced(g_id, cp_pct)
                            payload = goal_manager.build_reverie_checkin_payload(due_goal, due_cp, ai_name=ai_name)

                            def _on_accept_goal_checkin(p=payload["reverie_prompt"], gid=g_id, pct=cp_pct):
                                nonlocal pending_goal_checkin, persistent_checkin_card_active, active_persistent_goal_card
                                persistent_checkin_card_active = False
                                active_persistent_goal_card = None
                                goal_manager.mark_checkpoint_engaged(gid, pct)
                                pending_goal_checkin = {"goal_id": gid, "pct": pct, "awaiting_ack": True}
                                input_queue.put(p)

                            def _on_complete_goal_checkin(gid=g_id, pct=cp_pct):
                                nonlocal pending_goal_checkin, persistent_checkin_card_active, active_persistent_goal_card
                                persistent_checkin_card_active = False
                                active_persistent_goal_card = None
                                note = _build_default_goal_ack_note(gid)
                                ok_c, _, _ = goal_manager.record_progress(gid, note, checkpoint_pct=pct)
                                if pending_goal_checkin and pending_goal_checkin.get("goal_id") == gid and pending_goal_checkin.get("pct") == pct:
                                    pending_goal_checkin = None
                                if ok_c:
                                    gui.refresh_calendar_window()
                                    gui.refresh_budget_window()
                                    gui.append_system_notice(f"🎯 [{pct}% Check-in Completed]: Marked complete in Goal Tracker.")

                            def _on_ignore_goal_checkin(gid=g_id, pct=cp_pct):
                                nonlocal persistent_checkin_card_active, active_persistent_goal_card
                                active_persistent_goal_card = None
                                goal_manager.snooze_checkpoint(gid, pct, minutes=30)
                                persistent_checkin_card_active = False

                            gui.append_reverie_proposal_card(
                                note_text=payload["note_text"],
                                on_accept=_on_accept_goal_checkin,
                                on_ignore=_on_ignore_goal_checkin,
                                on_complete=_on_complete_goal_checkin,
                                complete_text="✓ Done",
                                header_text=f"🎯 MANDATORY {cp_pct}% GOAL CHECK-IN",
                                accept_text="Report Progress 💬",
                                secondary_text="Snooze 30m ⏳",
                                persistent=True
                            )
                            continue

                # Priority 1.5: Musical Reverie Check-In (Similar Music Suggestion when a song is played)
                if (
                    music_manager and
                    music_manager.is_playing and
                    not music_manager.is_paused and
                    not short_reverie_card_active and
                    not affinity.is_asleep and
                    not deep_mind_engine.is_active and
                    not scenario_engine.is_active
                ):
                    reverie_track = music_manager.consume_pending_music_reverie(min_elapsed_sec=8.0)
                    if reverie_track:
                        music_payload = music_manager.build_music_reverie_checkin_payload(
                            reverie_track, ai_name=ai_name
                        )
                        if music_payload:
                            short_reverie_card_active = True
                            last_reverie_check_time = time.time()

                            def _on_accept_music_reverie(p=music_payload["reverie_prompt"]):
                                nonlocal short_reverie_card_active
                                short_reverie_card_active = False
                                affinity.add_charge("Harmony", 0.12)
                                with neuro.lock:
                                    neuro.chemicals["dopamine"] = min(1.0, neuro.chemicals.get("dopamine", 0.5) + 0.10)
                                    neuro.chemicals["oxytocin"] = min(1.0, neuro.chemicals.get("oxytocin", 0.5) + 0.10)
                                    neuro.calculate_valence()
                                    neuro.save_state()
                                input_queue.put(p)

                            def _on_ignore_music_reverie():
                                nonlocal last_reverie_check_time, short_reverie_card_active
                                last_reverie_check_time = time.time()
                                short_reverie_card_active = False

                            gui.append_reverie_proposal_card(
                                note_text=music_payload["note_text"],
                                on_accept=_on_accept_music_reverie,
                                on_ignore=_on_ignore_music_reverie,
                                header_text="🎵 MUSICAL REVERIE // SIMILAR SONG SUGGESTION",
                                accept_text="Hear Suggestion 🎵",
                            )
                            continue

                # Priority 1.8: 100-Round Real-World Life Quest Reverie Check-In
                if (
                    idle_duration >= 35 and
                    life_quest_engine.has_pending_reverie() and
                    not life_quest_engine.has_active_quest() and
                    not short_reverie_card_active and
                    not persistent_checkin_card_active and
                    not affinity.is_asleep and
                    not deep_mind_engine.is_active and
                    not scenario_engine.is_active
                ):
                    quest_payload = life_quest_engine.get_pending_reverie(ai_name=ai_name)
                    if quest_payload:
                        short_reverie_card_active = True
                        last_reverie_check_time = time.time()

                        def _on_accept_quest_reverie(p=quest_payload["reverie_prompt"]):
                            nonlocal short_reverie_card_active
                            short_reverie_card_active = False
                            accepted_q = life_quest_engine.accept_reverie_into_active_quest()
                            if accepted_q:
                                _surface_life_quest_card(accepted_q)
                                affinity.add_charge("Curiosity", 0.14)
                                affinity.add_charge("Harmony", 0.10)
                            input_queue.put(p)

                        def _on_ignore_quest_reverie():
                            nonlocal last_reverie_check_time, short_reverie_card_active
                            life_quest_engine.ignore_pending_reverie(cooldown_rounds=25)
                            last_reverie_check_time = time.time()
                            short_reverie_card_active = False

                        gui.append_reverie_proposal_card(
                            note_text=quest_payload["note_text"],
                            on_accept=_on_accept_quest_reverie,
                            on_ignore=_on_ignore_quest_reverie,
                            header_text="🧭 IDLE REVERIE // REAL-WORLD SPARK",
                            accept_text="Hear Idea 💬",
                            secondary_text="Maybe Later ✕",
                        )
                        continue

                # Priority 2: 25-Round Macro Reverie Check-In (Surfaces at first ~40s conversational pause)
                if (
                    idle_duration >= 40 and
                    macro_reverie.has_pending_reverie() and
                    not short_reverie_card_active and
                    not persistent_checkin_card_active and
                    not affinity.is_asleep and
                    not deep_mind_engine.is_active and
                    not scenario_engine.is_active
                ):
                    macro_payload = macro_reverie.get_pending_reverie(ai_name=ai_name)
                    if macro_payload:
                        macro_arch = macro_payload.get("archetype", "grounded_equilibrium")
                        short_reverie_card_active = True
                        last_reverie_check_time = time.time()

                        def _on_accept_macro_reverie(p=macro_payload["reverie_prompt"], arch=macro_arch):
                            nonlocal short_reverie_card_active
                            short_reverie_card_active = False
                            macro_reverie.clear_pending_reverie()
                            macro_reverie.apply_acceptance_somatic_shift(arch, neuro, affinity)
                            shift_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
                            gui.update_telemetry(
                                vader_score=0.0,
                                current_tier=manual_persona_override or shift_felt["final_tier"],
                                neuro_data=neuro.chemicals,
                                esteem_val=esteem.current_t_score,
                                affinity_data=affinity.themes
                            )
                            input_queue.put(p)

                        def _on_ignore_macro_reverie():
                            nonlocal last_reverie_check_time, short_reverie_card_active
                            macro_reverie.clear_pending_reverie()
                            last_reverie_check_time = time.time()
                            short_reverie_card_active = False

                        gui.append_reverie_proposal_card(
                            note_text=macro_payload["note_text"],
                            on_accept=_on_accept_macro_reverie,
                            on_ignore=_on_ignore_macro_reverie,
                            header_text="🌿 DEEP REVERIE // HEART-TO-HEART",
                            accept_text="Check In 💬"
                        )
                        continue

                # Dynamic Cognitive Idle Check-In
                if (
                    idle_duration >= dynamic_idle_delay and
                    time_since_reverie_check >= dynamic_idle_delay and
                    not short_reverie_card_active and
                    not affinity.is_asleep and
                    not deep_mind_engine.is_active and
                    len(conversation_history) >= 2
                ):
                    short_reverie_card_active = True
                    last_reverie_check_time = time.time()

                    # Dynamically inspect real-time state if not already set
                    current_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
                    effective_tier = manual_persona_override or current_felt["final_tier"]
                    curiosity_level = affinity.themes.get("Curiosity", {}).get("intensity", 0.0)

                    # Determine effective reverie mode
                    has_dream_inquiry = bool(
                        curiosity_engine and curiosity_engine.has_pending_dream_inquiry()
                    )
                    check_mode = active_reverie_mode
                    if check_mode == "baseline":
                        if effective_tier in ["thoughtful", "melancholy"] or is_study_session_active:
                            check_mode = "thoughtful"
                        elif (
                            effective_tier in ["curious", "inquiry"]
                            or curiosity_level >= 0.40
                            or has_dream_inquiry
                            or bool(active_ambiguity_context)
                        ):
                            check_mode = "curious"

                    current_leap_key = None
                    consumed_live_ambiguity = False
                    if check_mode == "thoughtful":
                        reverie_prompt = "[System Event: Emotional tension or deep reflective quiet detected. Check in with gentle, observant somatic care.]"
                        card_note = f"{ai_name} looks over with quiet concern..."
                    elif check_mode == "curious":
                        curious_instructions = personas.load_persona("curious")
                        if active_ambiguity_context and not has_dream_inquiry:
                            consumed_live_ambiguity = True
                            reverie_prompt = (
                                f"[System Event: You've been pondering what they meant by their phrasing ({active_ambiguity_context}).\n"
                                f"Adhere to this mindset:\n{curious_instructions}\n"
                                f"Ask one targeted, insightful question to explore what they meant.]"
                            )
                            card_note = f"{ai_name} looks lost in thought, turning over an unanswered question..."
                        else:
                            curiosity_leap = curiosity_engine.generate_associative_leap()
                            if curiosity_leap:
                                payload = curiosity_engine.format_reverie_card_payload(
                                    leap=curiosity_leap,
                                    ai_name=ai_name,
                                    curious_instructions=curious_instructions
                                )
                                card_note = payload["note_text"]
                                reverie_prompt = payload["reverie_prompt"]
                                current_leap_key = payload["leap_key"]
                            else:
                                reverie_prompt = (
                                    f"[System Event: Natural curiosity sparked while quiet.\n"
                                    f"Adhere to this mindset:\n{curious_instructions}\n"
                                    f"Ask one targeted, conceptually deep question about their thoughts or recent topics.]"
                                )
                                card_note = f"{ai_name} looks lost in thought, turning over an unanswered question..."
                    else:
                        reverie_prompt = "[System Event: Quiet idle check-in.]"
                        card_note = f"{ai_name} looks over quietly, contemplating a gentle thought or check-in..."

                    def _on_accept_short(p=reverie_prompt, lk=current_leap_key, clr_amb=consumed_live_ambiguity):
                        nonlocal pending_curiosity_proposal, short_reverie_card_active, active_ambiguity_context, active_reverie_mode
                        short_reverie_card_active = False
                        if clr_amb:
                            active_ambiguity_context = ""
                            active_reverie_mode = "baseline"
                        if lk:
                            pending_curiosity_proposal = {"leap_key": lk, "turns": 0}
                        input_queue.put(p)

                    def _on_ignore_short(lk=current_leap_key):
                        nonlocal last_reverie_check_time, short_reverie_card_active, dynamic_idle_delay, active_ambiguity_context, active_reverie_mode, pending_curiosity_proposal
                        # DO NOT reset last_interaction_time here!
                        if lk:
                            curiosity_engine.record_proposal_feedback(lk, outcome="lukewarm")
                        pending_curiosity_proposal = None
                        last_reverie_check_time = time.time()
                        short_reverie_card_active = False
                        dynamic_idle_delay = random.randint(900, 1800)
                        active_ambiguity_context = ""
                        active_reverie_mode = "baseline"

                    gui.append_reverie_proposal_card(
                        note_text=card_note,
                        on_accept=_on_accept_short,
                        on_ignore=_on_ignore_short
                    )

                # Autonomous Agency Polling (wakeful tasks + sleep-only maintenance tasks; filtered in tick())
                time_since_agency_tick = time.time() - last_agency_tick_time
                if (
                    idle_duration >= MIN_IDLE_FOR_AGENCY and
                    time_since_agency_tick >= AGENCY_TICK_INTERVAL and
                    not deep_mind_engine.is_active and
                    not scenario_engine.is_active and
                    not agency_engine.is_busy
                ):
                    last_agency_tick_time = time.time()
                    current_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
                    active_tier = manual_persona_override or current_felt["final_tier"]

                    ctx = AgencyContext(
                        neuro=neuro,
                        esteem=esteem,
                        affinity=affinity,
                        memory=memory,
                        scenario_engine=scenario_engine,
                        email_service=email_service,
                        gui=gui,
                        avatar=avatar,
                        input_queue=input_queue,
                        homeostasis=homeostasis,
                        idle_duration=idle_duration,
                        current_tier=active_tier,
                        conversation_history=conversation_history,
                        personas=personas,
                        kg_engine=kg_engine,
                        media_processor=media_processor,
                        image_gen=image_gen,
                        music_gen=music_gen,
                        web_research=web_research,
                        library_engine=library_engine,
                        coding_engine=coding_engine,
                        curiosity_engine=curiosity_engine,
                        on_engage_study_session=engage_study_session
                    )
                    agency_engine.tick(ctx)

    worker_thread = threading.Thread(target=process_inputs, daemon=True)
    worker_thread.start()

    logger.info("GUI event loop started.")
    

    def start_email_listener():
        """Polls for unread emails every 60 seconds and triggers the email correspondence loop."""
        def _poll_loop():
            # Wait for onboarding to complete before polling
            onboarding_event.wait()
            check_email_task = CheckEmailTask()

            while True:
                try:
                    if email_service.is_configured and not agency_engine.is_busy and not is_cycle_active and not deep_mind_engine.is_active:
                        with agency_engine.lock:
                            agency_engine.is_busy = True

                        try:
                            current_felt = homeostasis.resolve_felt_state(neuro, esteem, affinity)
                            active_tier = manual_persona_override or current_felt["final_tier"]

                            ctx = AgencyContext(
                                neuro=neuro,
                                esteem=esteem,
                                affinity=affinity,
                                memory=memory,
                                scenario_engine=scenario_engine,
                                email_service=email_service,
                                gui=gui,
                                avatar=avatar,
                                input_queue=input_queue,
                                homeostasis=homeostasis,
                                idle_duration=time.time() - last_interaction_time,
                                current_tier=active_tier,
                                conversation_history=conversation_history,
                                personas=personas,
                                kg_engine=kg_engine,
                                media_processor=media_processor,
                                image_gen=image_gen,
                                music_gen=music_gen,
                                web_research=web_research,
                                library_engine=library_engine,
                                coding_engine=coding_engine,
                                curiosity_engine=curiosity_engine,
                                on_engage_study_session=engage_study_session
                            )

                            check_email_task.execute(ctx)
                        finally:
                            with agency_engine.lock:
                                agency_engine.is_busy = False

                except Exception as poll_err:
                    logger.debug(f"[Email Poller] Error: {poll_err}")

                time.sleep(60)

        threading.Thread(target=_poll_loop, daemon=True).start()

    start_email_listener()    
    
    gui.root.after(150, gui.mark_ready)
    gui.start()


if __name__ == "__main__":
    main()
