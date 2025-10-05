from transformers import AutoProcessor, AutoModelForImageTextToText
import torch
import base64, io, re
from PIL import Image
import textwrap

class SmolVLM256():
    def __init__(self):
        MODEL_ID = "HuggingFaceTB/SmolVLM2-256M-Video-Instruct"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16 if self.device=="cuda" else torch.float32
        ).to(self.device)

        # Saving old actions
        self.prev_actions = []

    def b64_to_pil(self, b64: str) -> Image.Image:
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

    def extract_action(self, raw: str) -> str:
        PATTERNS = [
        r"mouse_click\(\s*-?\d+,\s*-?\d+,\s*'(left|middle|right)'\s*\)",
        r"mouse_dblclick\(\s*-?\d+,\s*-?\d+,\s*'(left|middle|right)'\s*\)",
        r"mouse_move\(\s*-?\d+,\s*-?\d+\)",
        r"mouse_drag_and_drop\(\s*-?\d+,\s*-?\d+,\s*-?\d+,\s*-?\d+\)",
        r"scroll\(\s*-?\d+,\s*-?\d+\)",
        r"keyboard_type\('(?:[^'\\]|\\.)*'\)",
        r"keyboard_insert_text\('(?:[^'\\]|\\.)*'\)",
        r"keyboard_press\('(?:[^'\\]|\\.)*'\)",
        r"noop\(\)",
        ]
        RX = [re.compile(p) for p in PATTERNS]
        # kill code fences, bullets, and common prefixes
        s = raw.replace("```", " ").replace("**", " ")
        for pref in ("The output is:", "The correct output is:", "Output:", "Answer:", "-", "•"):
            s = s.replace(pref, " ")
        s = s.replace("’","'").replace("‘","'")  # normalize quotes

        # prefer first line; if no match, search whole text
        first = s.splitlines()[0].strip() if s else ""
        for rx in RX:
            m = rx.search(first)
            if m: return m.group(0)
        for rx in RX:
            m = rx.search(s)
            if m: return m.group(0)
        return "noop()"

    def build_messages(self, pil_img, goal_text: str):
    
        user_text = textwrap.dedent(f"""
            You are a web-testing agent. You ONLY see the screenshot.

            GOAL: {goal_text}

            OUTPUT RULES:
            - Output EXACTLY ONE line with EXACTLY ONE action.
            - Allowed actions ONLY (no others):
            mouse_click(x, y, 'left'|'middle'|'right')
            mouse_dblclick(x, y, 'left'|'middle'|'right')
            mouse_move(x, y)
            mouse_drag_and_drop(x1, y1, x2, y2)
            scroll(dx, dy)
            keyboard_type('text')
            keyboard_insert_text('text')
            keyboard_press('key_combo')
            noop()
            - Use INTEGERS for all coordinates.
            - DO NOT use backticks, bullets, or any extra words.
            - If unsure, output exactly: noop()

            VALID:
            mouse_click(640, 520, 'left')
            scroll(0, 600)
            keyboard_press('Enter')

            INVALID:
            The correct output is: mouse_click(640, 520, 'left')
            ```mouse_click(640, 520, 'left')```
            - mouse_click(640, 520, 'left')
        """).strip()

        return [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Return ONLY one valid BrowserGym action line. No prose."}
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": user_text},
                ],
            },
        ]

    def take_action(self, pil_img, goal_text: str, max_new_tokens=64):
        # Get input and tokenize
        inputs = self.processor.apply_chat_template(
            self.build_messages(pil_img, goal_text),
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Produce output
        with torch.no_grad():
            out = self.model.generate(**inputs, do_sample=False, top_p=1.0, max_new_tokens=max_new_tokens)

        # Only get the recent output
        input_len = inputs['input_ids'].shape[1]
        gen_ids = out[0, input_len:]
        text = self.processor.decode(gen_ids, skip_special_tokens=True)

        # Return the action being done
        action = self.extract_action(text)
        print(action)
        self.prev_actions.append(action)
        return action