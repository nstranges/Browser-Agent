import os
from pathlib import Path

MINIWOB_DIR = Path(r"miniwob/miniwob").resolve()
os.environ["MINIWOB_URL"] = MINIWOB_DIR.as_uri() + '/'

from PIL import Image
import io
from vlm_model import SmolVLM256
import browsergym.core
import browsergym.miniwob
import gymnasium as gym
from gymnasium import envs

view_browser = False

# Creating the environment
#"browsergym.visualwebarena:open_missions-v1"
env = gym.make("browsergym/miniwob.click-color", headless=not view_browser)
obs, info = env.reset(seed=0)
done = False
print('Loaded the environment')

# Making the model
model = SmolVLM256()

while not done:
    # Get screenshot
    if "screenshot_b64" in obs and obs["screenshot_b64"]:
        pil = model.b64_to_pil(obs["screenshot_b64"])
    elif "screenshot" in obs and isinstance(obs["screenshot"], (bytes, bytearray)):
        pil = Image.open(io.BytesIO(obs["screenshot"])).convert("RGB")
    else:
        # Try to take a screenshot of the environment
        try:
            page = env.unwrapped.page
            png_bytes = page.screenshot(full_page=False)
            pil = Image.open(io.BytesIO(png_bytes))

        except:
            raise RuntimeError("No screenshot found in observation.")

    goal = info.get("goal") or obs.get("utterance") or "Complete the task."
    action = model.take_action(pil, goal)

    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

print("final reward:", reward)
env.close()
