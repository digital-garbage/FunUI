# FunUI (formerly FunPack)


**Welcome to FunUI repository - an open-source video generation and editing studio.**

<p align="left">
  <a href="https://ko-fi.com/M4M61MBGIT"><img src="https://img.shields.io/badge/Support%20me%20on%20Ko--fi-FF5E5B?style=for-the-badge&amp;logo=kofi&amp;logoColor=white" alt="Ko-fi" height="36"></a>&nbsp;
  <a href="https://patreon.com/digitalgarbage?utm_medium=unknown&amp;utm_source=join_link&amp;utm_campaign=creatorshare_creator&amp;utm_content=copyLink"><img src="https://img.shields.io/badge/Become%20a%20Patron-FF424D?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="Patreon" height="36"></a>&nbsp;
  <a href="https://cloud.vast.ai/?ref_id=308176"><img src="https://img.shields.io/badge/Run%20on-Vast.ai-BCFF41?style=for-the-badge&amp;logoColor=000000" alt="Vast.ai" height="36"></a>
</p>

> [!IMPORTANT]
> Some issues or undiscovered bugs may remain in stable releases.
> If you discover a bug or wish to suggest a new feature, please open a new issue in this repo's Issues.

> [!WARNING]
> Helper is still a work in progress. It may loop, misunderstand your intent or misuse a tool. Review every proposed change before accepting it.

## Installation

Quickly install FunUI based on your desired workflow:

Full bundle (UI+backend), both run on the same machine:

```
curl -fsSL https://raw.githubusercontent.com/digital-garbage/FunUI/stable/install.sh | bash -s -- bundle
```

UI only (e.g. for thin clients) - access the backend via SSH:

```
curl -fsSL https://raw.githubusercontent.com/digital-garbage/FunUI/stable/install.sh | bash -s -- ui
```

Backend only (e.g. for rental instances/remote machines) - accessed via SSH:

```
curl -fsSL https://raw.githubusercontent.com/digital-garbage/FunUI/stable/install.sh | bash -s -- backend
```

Paste the line into a terminal (Terminal on macOS, any terminal on Linux) and press Enter. When it finishes:

- **Full bundle or UI only:** open a new terminal, type `funui` and press Enter. FunUI opens in your browser. (`~/FunUI/funui.sh` does the same.)
- **Backend only:** start it in a terminal with `funui-backend`; its logs stay visible and Ctrl+C stops it. To start it when installation finishes, add `--run-after-installation` to the install command. Then, on your own computer, open FunUI and connect in **Settings > Backend** with that machine's ssh address.
- **Everything on one remote machine, no SSH:** run `funui-backend --host 0.0.0.0` there and open the link it prints (`http://<its address>:8190/fun/?key=...`) in your browser. On a rental behind a gateway the printed address can be a private one: start with `--address <public name>` to print an `https://<public name>/fun/?key=...` link instead (for a tunnel or gateway that serves it). Anyone who can reach that port and has the key can use it, so open the port only to yourself.
- **Logs** show generation milestones, enabled enhancements, sampling progress, elapsed time and problems by default. Run `funui --xverbose` for detailed client and automatically started local backend logs. For a separately started machine, use `funui-backend --xverbose` there. Its terminal and the UI Log page share that setting. Use both flags when diagnosing transfers end to end.
- **Faster downloads from a rental:** on a rental that forwards a port to you, start the backend with `funui-backend --direct` (it then listens on every network interface, protected by the key and the encryption) and results come straight over the internet, encrypted, beside the SSH connection. It is off unless you ask, and SSH carries everything if the port does not answer.

Running the same install line again updates FunUI. It works on Linux and macOS. If git, Python 3.10+, ffmpeg or ssh is missing, the installer offers to install it with the system's package manager (on macOS, with Homebrew). Models go in `~/FunUI/models`; models already in a ComfyUI install are found and used where they are.

Check Settings > About FunUI after installing to see which version you have.

## What's FunUI?

The main idea behind FunUI is gathering as many useful features as possible inside one app, while offering a thought-out interface designed for maximum speed of daily operation.
Since version v6, FunUI swapped the ComfyUI backend for its own backend to achieve certain degree of freedom and feature-independence, while matching ComfyUI's results and, on an RTX PRO 6000, running at roughly its speed.

How does it do it?

- **Own backend:** no complicated node graphs and connections, multiple built-in optimizations and a structure that remains simple while being advanced.
- **Timeline:** add videos, audio, pictures, effects and text. Crop, split, move and render.
- **Media bin:** upload media, select and clear aspect ratio sources and references/starting images in one click.
- **Prompt management:** build your shortcuts (keywords that expand into full sentences and act like wildcards), use variables (type $variable_name in the prompt and it's replaced with its value), prepend and append text to each scene's prompt with Prefix and Postfix, and split scenes on timeline automatically with Cut words in your prompt.
- **Advanced prompt enhancement:** a language model rewrites each prompt, can look at the scene's picture or the last frame of the previous scene, and keeps one running conversation across your scenes, with long ones summarised automatically. Chat with it, leave comments on its rewrites, pass it your ratings, and keep Notes it can edit itself. Every instruction it is given is editable, with macros such as `[[PREVIOUS_MODEL_OUTPUT]]` and `[[LAST_USER_COMMENT]]` that fill in from your conversation. For the Enhancer and the Helper, the recommended models are Ternary-Bonsai (currently by far the best for both) and Gemma 4.
- **Projects:** switch between different pipelines in one click.
- **Controls:** fast access to sampler settings, project settings and customizable picker wheel - what's most used is most accessible.
- **Features:** lots of operations such as upscaling, interpolation, inference speedup techniques, mixed precision - already built-in or can be activated and installed within 3 clicks.
- **Designed to tend to your taste:** rate resulting videos and compatible features will react according to your ratings, gradually changing outputs according to your preferences.

FunUI opens in your browser at `127.0.0.1:8189/fun/`. It finds its backend on its own: on the same machine, or on another one over SSH.

## A look around

Every picture below is the real app, shown with an abstract demo project (clips made with ffmpeg, no model output).

### Write the story once

Composer holds the whole story in one box. A configured cut word in the prompt splits it into scenes. Line breaks stay within the scene. `$variables` fill in what repeats, and shortcuts keep your own wording close. The optional Enhance tab has a language model polish each prompt.

<p align="center"><img src="docs/images/composer-story.jpg" alt="Composer, Global prompt tab" width="900"></p>
<p align="center"><img src="docs/images/composer-enhance.jpg" alt="Composer, Enhance tab" width="900"></p>

### Start a project in three steps

The Project Setup Wizard picks your look, names the project and offers a short tour. No tabs, one step at a time.

<p align="center"><img src="docs/images/wizard.jpg" alt="Project Setup Wizard" width="900"></p>

### Pipeline as cards, not a graph

Each model comes as a few fixed stations: model, prompt, size, sampling. Pick a file in each card and add features on top. FunUI says when everything is filled and names the first thing missing when it is not.


### Every module, one place

Modules announce their own settings, so Models & Pipeline is always complete. Turn any module on or off in Settings ▸ Models & Pipeline.


### Quick sampler settings

Steps, sampler, scheduler, seed and the common switches are one click away from the timeline, without leaving the clip you are working on.

<p align="center"><img src="docs/images/sampler.jpg" alt="Quick sampler settings" width="900"></p>

#### Short MiniMax H3 runs

Try `h3_adaptive` with `linear_quadratic`. In **Two stages**, use 5 small steps and 3 full-size steps for quality, or 3 and 2 for previews. Leave both full-size menus on **Same as the first stage**, use spectral resizing and leave **Finish the video in the first stage** off. For exactly eight or five denoiser evaluations, disable the optional **Turbo sampler** module. It can replace the selected sampler and add a polish pass. Turbo checkpoints still work.

The revised `h3_adaptive` uses Consistency for both video and audio. It matches `consistency` at the first resolution and uses a separate deterministic noise sequence after resizing. Existing presets using this sampler will produce different results. The optional `h3_balanced` schedule divides progress between unshifted time and the average of the video and audio noise levels, then recalculates the remaining steps after spectral resizing. Quality across checkpoints still needs full-model testing.

For experimental video detail, choose `h3_detail` and `h3_refine` with the same stage settings. The sampler leaves the small stage alone. At full resolution it compares local contrast across successive clean predictions within each frame. It leaves local peaks, troughs and flat areas alone. On stable transitions it adds up to 6% of the shared contrast, limited by the surrounding range, and reuses up to 5% of the previous video noise amplitude on intermediate updates. Where predictions disagree, a one-cell shift that reduces patch error by over 75% can recover up to 3% contrast in changing regions. This fallback uses only the current prediction for the adjustment and leaves noise reuse unchanged. Two-step refinement only applies the contrast adjustment. Audio follows the same Consistency update. The scheduler keeps the linear-quadratic grid except for a slightly lower final nonzero noise level shared by both streams.

The full-size menus also accept independent overrides. `beta57` uses the [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF/blob/main/__init__.py) beta preset with parameters 0.5 and 0.7.

### Picker wheel

Press the middle mouse button anywhere and your most used actions fan out under the pointer. Release on one to run it. Which actions appear is up to you.

<p align="center"><img src="docs/images/wheel.jpg" alt="Picker wheel" width="900"></p>

### Train your own LoRA (add-on)

Teach the model your style from your own media and results you rated. Pick the data, describe each item, press Start training. It is an add-on you switch on in Settings ▸ Models & Pipeline, and it has been run on MiniMax H3 only.

<p align="center"><img src="docs/images/training-data.jpg" alt="LoRA training, data step" width="900"></p>
<p align="center"><img src="docs/images/training-tags.jpg" alt="LoRA training, tags step" width="900"></p>
<p align="center"><img src="docs/images/training-train.jpg" alt="LoRA training, train step" width="900"></p>

### Dark or light

<p align="center"><img src="docs/images/studio-light.jpg" alt="Light theme" width="900"></p>

## Models

FunUI's own backend runs MiniMax H3 and Stable Diffusion 1.5, matching ComfyUI's results, and on an RTX PRO 6000 at roughly its speed. Lightricks LTX 2.3 and 2.5 come back as they are ported.

## Documentation

Start with [How to start generating with FunUI](docs/how-to-start.md). The app also has a guided tour: Help -> Start tour.

The UI building blocks and design rules are in [docs/ui-kit-reference.md](docs/ui-kit-reference.md) and [docs/ui-design-guidelines.md](docs/ui-design-guidelines.md).

Version history is available in [CHANGELOG.md](CHANGELOG.md).

## Feedback

If you have suggestions, questions, or ideas for new features, feel free to open an issue or submit a pull request.

## Intent

FunUI is provided under GNU General Public License V3, which gives you broad rights to use, modify and distribute the original/modified version of it as long as the original license text is included. FunUI places no limitations on types of content you can generate by using it, meaning both SFW and NSFW content are fine as long as you don't violate your local laws. GPLv3 does not grant you rights for such violations.

However, I do not endorse using FunUI and/or demonstrating it alongside morally and legally questionable/prohibited content, including:
- Non-consensual explicit depiction of a real person;
- Explicit depiction of minors;
- Depiction of violence and gore targeted at a real person.

I do not provide support to users who use FunUI in such cases, and in case I detect it, any support will be immediately ceased.

Thanks for understanding.

## Thank you

I express my deepest gratitude to everyone who inspired FunUI, helped with its development at any stage, and whose ideas and researches have been ported into it:

- ComfyUI (GPL-3.0) by comfyanonymous and contributors, and its whole community - FunUI's MiniMax H3 denoiser, video and audio autoencoders, Qwen3-VL text encoder and sampling math are ported from ComfyUI's code and checked against it;
- Anthropic and Claude Code;
- Google's Gemma 4 prompt-format documentation shaped how the Helper talks to its model;
- The Cline project: its openly published agent prompt (Apache-2.0) inspired the Helper's tool-use rules; no text was copied;
- [PrismML's llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) (PrismML) - runs the ternary GGUF files (Ternary Bonsai and the like) for the prompt enhancer; FunUI builds and starts its server itself;
- [RFC 8439](https://www.rfc-editor.org/rfc/rfc8439) (ChaCha20 and Poly1305, by Y. Nir and A. Langley) - the scrambling used for FunUI's light privacy between the page and the backend, written out natively;
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and the `gguf` package - the block layouts of quantized `.gguf` files, read by FunUI's own unpacker;
- ComfyUI-H3-SLA-Attention (MIT) - the SLA block-sparse attention for MiniMax H3 is ported from it, and its kernel and block map come from [LightX2V](https://github.com/ModelTC/LightX2V) (Apache-2.0);
- [Veda](https://github.com/veda-sparse/Veda-on-ComfyUI) by veda-sparse (MIT; paper "Veda: Scalable Video Diffusion via Distilled Sparse Attention", Han, Yang, Hu, Mei, Jiang and Qi, ICML 2026, arXiv 2605.30325) and its training code [Miowtion](https://github.com/veda-sparse/Miowtion) (MIT) - the "veda" method of the loader's sparse attention (tiling, tile plans, predictor scoring and tile selection) is rewritten from their code; its INT8 kernel derives from [SageAttention](https://github.com/thu-ml/SageAttention) 1.0.6 by Jintao Zhang and Haofeng Huang (BSD-3-Clause). Licence notices in `engine/modules/sla/VEDA-NOTICE.txt`. The Veda predictor files are not part of FunUI: they stay under the MiniMax H3 Community License and are downloaded by you, on your click, from their official Hugging Face repositories;
- CosPert (arXiv 2611.22318) - the idea of a small structured push on the attention input at the first step, which decides the layout, behind the Attention explorer's layout modes; here the push is a fixed set of modes that your ratings choose from;
- ComfyUI-MiniMaxH3_LatentUpscaler by Tr1dae - the tiled H3 decode and the X2 Detail VAE output handling are ported from its "VAE Decode (fast)";
- the authors of the papers behind the sampling modules: ALG (arXiv 2506.08456), FreeSliders (2511.00103), Decisiveness (2510.01184), momentum (2602.20360), "Pulling The REINS" (2606.17257) STAS (2603.17825) and GSRS (2610.21129, Dai, Chen, Wen, Zhuang, Chen, Zeng: the rising sparsity schedule in SLA);
- [Inter](https://github.com/rsms/inter) and IBM Plex Mono - the fonts of the app (SIL Open Font License; copies in `app/assets/fonts`);
- [musubi-tuner](https://github.com/kohya-ss/musubi-tuner) by kohya-ss (Apache-2.0) - the LoRA training add-on's loop (which layers get a LoRA, per-block checkpointing, noise sampling and loss weighting, optimizer and learning rate) and its block swap (a number of transformer blocks kept in system memory) follow its MiniMax H3 training recipe;
- pi-H3 few-step support (2 and 4 steps) is ported from [pi-H3](https://huggingface.co/Lakonik/pi-H3) and [ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) by Hansheng Chen (Lakonik) (Apache-2.0; paper arXiv 2611.22287); licence notice in `engine/modules/few_step/pi_h3`;
- PTD few-step support for MiniMax H3 is ported from [ComfyUI-PTD-Compact](https://github.com/Nynxz/ComfyUI-PTD-Compact) by Nynxz (Apache-2.0), which builds on [ComfyUI-PTD](https://github.com/vita-epfl/PTD-inference) by EPFL VITA Lab (Apache-2.0; paper "Parametric Trajectory Distillation for Few-Step Video Generation", arXiv 2610.11498) and on ComfyUI-MiniMaxH3-PTD by taobao-content-ai (Apache-2.0); licence notice in `engine/modules/few_step/ptd`;
- AnyFlow 2.0 few-step support is ported from NVIDIA's [AnyFlow](https://github.com/NVlabs/AnyFlow) (Apache-2.0; paper "AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression", arXiv 2612.05524), reading the [sfumato-ai conversion](https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors) of its adapters; licence notice in `engine/modules/few_step/anyflow`;
- NVIDIA and the NVIDIA Video Effects SDK (`nvidia-vfx`, NVIDIA's own licence) - the NVIDIA RTX add-on provides Super Resolution in Upscale and Frame Generation in Interpolate; FunUI installs it only when you switch the add-on on;
- NVIDIA and the authors of Sol-H3 (arXiv 2609.35110, NVlabs/Sana, Apache-2.0) - the MXFP8 loader option (which blocks stay in bf16) and the Two stages setting (the cross-resolution schedule) follow its recipe;
- Tero Karras, Miika Aittala, Timo Aila and Samuli Laine (Elucidating the Design Space of Diffusion-Based Generative Models, arXiv 2206.00364) - the churn idea (fresh noise added during sampling) behind the Turbo sampler's fresh-noise step;
- Don Mitchell and Arun Netravali (the cubic filter family, SIGGRAPH 1988), Edwin Catmull and Raphael Rom (the Catmull-Rom spline, 1974) and Claude Duchon (the Lanczos window, 1979) - the Mitchell, Catmull-Rom and Lanczos choices when Two stages resizes the latent;
- NVIDIA and the authors of Open-H3-Regenerate-2K (NVlabs/Sana) - the refiner LoRA's published layout, sampling recipe (a second stage at the full size) and strength convention that the LoRA Loader's Diffusers-layout reading and its "Apply to stage" option are built for; and Kijai, whose published conversion notes (fused attention, order of the gated MLP halves) were used to check our translation;
- Katherine Crowson and [k-diffusion](https://github.com/crowsonkb/k-diffusion) (MIT), and Cheng Lu et al. (DPM-Solver++, arXiv 2211.01095) - the Euler and DPM++ 2M step loops and the Karras schedule of the native sampler; ComfyUI's arithmetic for the SD 1.5 noise levels and normal schedule was followed so results match it;
- OpenAI [CLIP](https://github.com/openai/CLIP) (MIT) - the text tokenizer's vocabulary and merge files and its byte-pair method; Robin Rombach, Andreas Blattmann and the CompVis team (Latent Diffusion, arXiv 2112.10752, MIT) - the SD 1.5 denoiser and image autoencoder layout, written fresh for the native backend;
- Timothy Lottes (NVIDIA, FXAA) - the idea behind the Post setting "Smooth jagged edges": soften only the pixels on a contrasty edge (written fresh, not copied);
- LBH-123-AI ([Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler)) and TripleHeadedMonkey ([ComfyUI-MiniMaxH3_LatentUpscaler](https://github.com/TripleHeadedMonkey/ComfyUI-MiniMaxH3_LatentUpscaler)) - the H3 latent upscaler network (rebuilt from the published weights, not copied) and its use as the Two stages enlarge option;
- TensorForger ([ComfyUI-Steppe](https://github.com/TensorForger/ComfyUI-Steppe), MIT) - the Steppe H3 video upscaler network and sampler behind Two stages' "Steppe upscaler" finish (the code sits in `engine/modules/two_stage/steppe`, licence notice there). The Steppe model files stay under the MiniMax H3 Community License and are downloaded by you from [TensorForger/Steppe-H3-Video](https://huggingface.co/TensorForger/Steppe-H3-Video);
- MiniMax and the MiniMax-H3-Image model ([MiniMax-AI/MiniMax-H3-Image](https://github.com/MiniMax-AI/MiniMax-H3-Image)) - the MiniMax H3-Image pipeline (loading, image conditioning and VAE) follows ComfyUI's support for it. The model files are not part of FunUI: they stay under the MiniMax-H3-Image Community License (Copyright © 2026 MiniMax. All Rights Reserved.), which excludes use in the European Union, the United Kingdom, the Republic of Korea and the United States, and are downloaded by you;
- Alibaba ([SparkStreamer-H3](https://huggingface.co/alibabagroup), Apache-2.0) - the idea and the weights format behind Streaming's adapter slot: role-split LoRA, RoLA attention, few-step consistency sampling and camera conditioning; FunUI's version is its own port, with the adapter file read as published.
- mikusama99 ([H3 Mix Forcing](https://huggingface.co/mikusama99/h3-mixforcing-checkpoint-1200-inference), code Apache-2.0) - the Mix Forcing LoRA and its streaming rules (one prompt per chunk, reference and prompt rows kept apart, a 12-chunk window of stored keys and values, fixed reference times); FunUI's Streaming follows them in its own code, and the LoRA file is read as published.
- MIT HAN Lab ([SVDQuant](https://arxiv.org/abs/2411.05007), [Nunchaku](https://github.com/nunchaku-tech/nunchaku), Apache-2.0) - the idea behind the fp8_rot_fp4 weights: a small low-rank part kept in bf16 beside 4-bit weights; FunUI's version is its own code.
- Daniel Bolya and Judy Hoffman ([ToMe](https://arxiv.org/abs/2210.09461), [ToMeSD](https://arxiv.org/abs/2303.17604), MIT) and Ethan Smith et al. ([ToDo](https://arxiv.org/abs/2402.13573)) - the idea behind Token merging: similar tokens share one pass through the big layers; FunUI's version is its own code.
- Sulphur AI ([SulphurAI/Sulphur-3](https://huggingface.co/SulphurAI/Sulphur-3)) - the H3 corrector setting: its trained corrector files and its ComfyUI nodes (network, residual cap) are the model for FunUI's own version, which reads the same files;
- The Turbo sampler (stochastic flow step, polish step) rests on consistency models (Song, Dhariwal, Chen, Sutskever; arXiv 2303.01469), latent consistency models (Luo, Tan, Huang, Li, Zhao; arXiv 2310.04378) and the ancestral noise injection of k-diffusion by Katherine Crowson; its second-order late steps reuse Distilled Flow;
- [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) (Apache-2.0) - the int8 rotated weight format (Hadamard rotation per group of 256) and optional INT8 attention used by the native backend;
- Qwen team (Alibaba, Apache-2.0) - the Qwen tokenizer vocabulary and merge files used by the H3 text encoder;

Without all of you, this project would've been impossible.

With <3

DigitalGarbage
