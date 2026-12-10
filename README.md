# Cartoon Studio HF

Remake a short video you like with **your own cartoon characters**, using free open
video models on **Hugging Face**. No paid credits needed.

It's the Hugging Face edition of Cartoon Shorts Studio: the same 5 steps, but step 4
makes the clips for you.

## Start
Double-click **start.bat**. It opens http://127.0.0.1:5001 in your browser.
(The first run installs what it needs, which takes a minute.)

It uses port 5001, so it can run at the same time as Cartoon Shorts Studio (port 5000).

## How it works
1. **Original:** drop in the video you want to remake. The app measures its length, shots,
   layout, caption and sound.
2. **Characters:** describe your new characters and the setting.
3. **Story:** let Gemini or ChatGPT describe what happens, with your characters.
4. **Make clips:**
   - Make **picture 1** (first frame) and **picture 2** (last frame) in ChatGPT or Gemini
     with the copied prompts, then add them to their cards.
   - Pick a **video model** and click **Make all clips**. The app splits the video into clips
     the model can make, makes each one on Hugging Face, and starts each clip from the
     last frame of the one before, so they join smoothly.
5. **Finish:** your clips are already in place. Write the caption, choose the sound and
   click **Make my video**. The result is a 9:16 video in the `output` folder.

## Video models
| Model | Longest clip | Notes |
|---|---|---|
| **LTX-2.3** (default) | 10 s | Sharp 1024x576 at 24 fps; the last clip can end exactly on picture 2 |
| **Wan 2.2 Fast** | 5 s | Starts from a picture only |

Both run on Hugging Face's free shared GPUs ("ZeroGPU" Spaces):
- **Daily limit:** everyone gets some free GPU time a day. When it runs out, the app says so;
  it refills over the next hours.
- **More time:** add a free Hugging Face token in **Settings** (create a *Read* token at
  https://huggingface.co/settings/tokens). It's saved in `config.json`, which is never uploaded.
- **Spaces can change:** they belong to their authors. If one stops working, the app tells
  you; switch to the other model. The Space names are in `hf.py`.
- **Quality:** good for open models, but not as polished as Kling or Veo, especially in
  keeping characters identical across many clips.
