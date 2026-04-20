import os

# 1. Force the backend BEFORE any other imports
os.environ["MUJOCO_GL"] = "egl"

# 2. Now import the heavy machinery
import robosuite as suite
import mujoco
import numpy as np

print("=" * 50)
print(f"Requested MUJOCO_GL: {os.environ.get('MUJOCO_GL')}")
print(f"MuJoCo Version: {mujoco.__version__}")
print("=" * 50)

# 3. The Ultimate Test: Force a render
try:
    print("Attempting to initialize the EGL rendering context...")
    
    # We load a bare-minimum environment just to trigger the camera
    env = suite.make(
        env_name="Lift",
        robots="Panda",
        has_renderer=False,       # No on-screen window
        has_offscreen_renderer=True, # Yes, we want the headless array
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
    )
    
    env.reset()
    img = env.sim.render(camera_name="agentview", height=256, width=256, depth=False)
    
    print("SUCCESS! The rendering context initialized perfectly.")
    print(f"Rendered Image Shape: {img.shape}")
    
    # If the backend is successfully forced to EGL, this will run cleanly. 
    # If EGL is missing or failing, it will throw a massive fatal crash right here.

except Exception as e:
    print("\n[!] FATAL RENDER ERROR [!]")
    print("The backend failed to initialize. You might be missing EGL drivers.")
    print(e)
print("=" * 50)
