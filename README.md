# N2F Baselines: Reproduced Novel-to-Film Pipelines

This repository provides the source code used to reproduce five representative novel-to-film baselines: **Video-Claw**, **MM-StoryAgent**, **MovieAgent**, **VideoGen-of-Thought (VGoT)**, and **ViMax**. The reproduced systems preserve the principal planning structure of each baseline while adapting their input interfaces, prompts, and generative backends to a unified long-form novel-to-video setting.

This is a code-only release. It includes source code, prompts, configuration files, dependency specifications, and launcher scripts. Model weights, generated results, intermediate artifacts, virtual environments, caches, and credentials are intentionally excluded.

## Repository Structure

```text
N2FBaseline/
├── Video-Claw/
├── MM-StoryAgent/
├── MovieAgent/
├── VGoT/
├── ViMax/
└── README.md
```

## Method Overview

### Video-Claw

**Original pipeline.** Video-Claw formulates long-video production as an interactive and editable multi-stage agent workflow. Given a creative concept or story synopsis, the system sequentially performs screenplay generation, character and scene modeling, shot-level storyboard planning, reference-frame generation, video synthesis, and post-editing. Structured scripts and multimodal assets are propagated through a project session, enabling downstream stages to inherit narrative, character, and scene constraints from upstream stages.

**Reproduced pipeline.** The six-stage agent architecture and its asset-passing mechanism are retained, while the input is changed from a short creative concept to a complete novel. Gemini 3.1 Pro is used for faithful screenplay adaptation, character analysis, and storyboard planning; Gemini 3.1 Flash Image generates character, scene, and shot-reference images; and Wan 2.7 generates shot videos. The original short-drama prompts for conflict intensification, plot twists, fixed episode duration, and fixed script length are removed. The revised prompts introduce source-faithfulness, single-episode adaptation, event-order preservation, character-relation preservation, dialogue retention, and consistent 2D animated-film constraints. The reproduced pipeline is:

```text
Novel
  -> faithful single-episode screenplay
  -> character and storyboard planning
  -> character, scene, and reference-frame generation
  -> shot-level video generation
  -> narration, subtitle, audio, and final-video editing
```

### MM-StoryAgent

**Original pipeline.** MM-StoryAgent models narrated storybook-video generation as a collaborative process across text, image, speech, sound, and music agents. A question-answering story writer first refines the story setting, an outline writer constructs a chapter-level narrative, and a chapter writer expands the outline into page-level units. Image, speech, sound-effect, and music agents subsequently generate aligned multimodal assets, which are combined by a video-composition agent.

**Reproduced pipeline.** The hierarchical outline-chapter-page representation and the use of page sequences as the interface between planning and rendering are retained. The input is changed from a topic-level story setting to a complete novel. Gemini 3.1 Pro generates a source-faithful outline and page sequence, Gemini 3.1 Flash Image generates page illustrations, and MusicGen generates background music. Prompts that encourage unconstrained bedtime-story expansion are replaced by constraints on source faithfulness, major events, character relations, temporal order, and the exclusion of unsupported plot additions. The image prompts further specify a hand-drawn 2D animation style, watercolor backgrounds, warm cinematic lighting, and stable character appearance. The current reproduction activates the image and music branches, while the independent speech and sound-effect branches are disabled. The reproduced pipeline is:

```text
Novel
  -> source-faithful chapter outline
  -> page-level narrative sequence
  -> page illustrations and background music
  -> captioned slideshow composition with visual transitions
```

### MovieAgent

**Original pipeline.** MovieAgent employs hierarchical multi-agent chain-of-thought planning. A Screenwriter Agent decomposes a movie synopsis into sub-scripts and character relations; a Scene Planning Agent produces scene-level descriptions, emotional tones, props, and cinematographic requirements; and a Shot Plot Create Agent generates shot-level visual and dialogue specifications. Character-conditioned image, speech, talking-character, and image-to-video modules then render the planned shots before final assembly.

**Reproduced pipeline.** The sub-script-scene-shot planning hierarchy and character-reference conditioning are retained. Manual preparation of the movie synopsis and character data is replaced by automatic construction from a complete novel. Gemini 3.1 Pro performs long-text character analysis, structured character extraction, and the three planning stages. The `NanoBanana` image tool, backed by Gemini 3.1 Flash Image in this reproduction, generates character `best.png` portraits and shot images, while WAN27 generates shot videos. The revised prompts add structured identity, appearance, personality, historical setting, and clothing attributes; animated-film appearance, character consistency, cinematic composition, detailed backgrounds, and text-overlay suppression; and visual dialogue-performance constraints such as lip motion, facial expression, and turn-taking. The reproduced pipeline is:

```text
Novel
  -> structured character profiles and MovieScript
  -> character portrait generation
  -> sub-script, scene, and shot planning
  -> character-conditioned shot images
  -> image-to-video shot generation
  -> hierarchical movie assembly
```

### VideoGen-of-Thought (VGoT)

**Original pipeline.** VGoT decomposes multi-shot video synthesis into dynamic storyline modeling, avatar-conditioned identity propagation, and adjacent latent transition. It expands a short input into coherent shot descriptions and constructs fine-grained prompts along five dimensions: Character, Background, Relation, Camera Pose, and HDR Description. The method generates avatar images representing characters or narrative stages and injects their identity features into shot keyframes through Kolors IP-Adapter. During video diffusion, the final latent of one shot contributes to the initial latent of the next shot, thereby improving continuity across shot boundaries.

**Reproduced pipeline.** Dynamic storyline planning, five-dimensional shot representations, avatar generation, shot-level avatar assignment, and identity conditioning are retained. Gemini 3.1 Pro converts a complete novel into a 25-shot storyline and generates avatar and shot prompts. Gemini 3.1 Flash Image generates avatars and avatar-conditioned keyframes, while Wan 2.7 generates videos from the keyframes. Identity is propagated explicitly in image space: each shot is assigned an avatar, and related shots may reuse the same character or narrative-stage avatar as their reference condition. The revised prompts preserve the main storyline, characters, key events, and visual information; add a consistent 2D animation style and character-appearance constraints; and introduce a Dialogue field with separate speech, lip-motion, music, and sound-effect requirements for speaking and non-speaking shots. The reproduced pipeline is:

```text
Novel
  -> 25-shot dynamic storyline
  -> avatar generation and shot-level assignment
  -> avatar-conditioned keyframe generation
  -> Wan 2.7 video generation using each keyframe as reference image and first frame
  -> sequential shot composition
```

### ViMax

**Original pipeline.** ViMax formulates multi-shot video generation as an agentic workflow driven by character modeling, storyboard design, camera-tree construction, and reference-image management. The system extracts characters, generates multi-view portraits, designs shots, decomposes each shot into first-frame, last-frame, motion, and audio descriptions, and constructs a camera tree describing view inheritance and transitions. A reference-image selector then chooses visual conditions from character portraits, same-camera history, and parent shots before shot videos are generated and concatenated.

**Reproduced pipeline.** Character extraction, multi-view portraits, Storyboard Artist, camera-tree construction, reference-image selection, transition videos, first/last-frame conditioning, and asynchronous dependency management are retained. Gemini 3.1 Pro performs text understanding, character analysis, storyboard generation, and reference selection. Gemini 3.1 Flash Image generates character portraits and shot frames, while Wan 2.7 R2V generates 1080P, five-second shot videos. The original example constraint of a fast-paced video with no more than 15 shots is removed. The revised prompts introduce source-faithfulness, unrestricted shot planning, preservation of characters and emotions, consistent Ghibli-inspired 2D animation, non-photorealistic rendering, stable character design, and family-safe descriptions for young characters. The reproduced pipeline is:

```text
Novel
  -> character extraction and storyboard planning
  -> camera-tree construction
  -> multi-view portraits and reference-managed first/last frames
  -> shot-level video generation
  -> final video concatenation
```

## Environment and Resources

Each baseline should be installed in an independent environment because dependency versions may conflict. Enter the corresponding baseline directory and install its dependencies using the provided specification, for example:

```bash
cd <BASELINE>
pip install -r requirements.txt
```

Before execution:

1. Download and configure the model weights required by the corresponding project. Weights are not included in this repository.
2. Export the required credentials, such as `GEMINI_API_KEY` and `DASHSCOPE_API_KEY`. All credentials in this release are represented by placeholders.
3. Review the model-specific YAML and JSON configurations and update external model paths when necessary.
4. Update the input, output, project-root, and Python paths in `batch_run.sh`. Some launchers retain absolute paths from the reproduction environment.
5. Place the input novels as UTF-8 `.txt` files in the directory specified by the launcher.

## Execution

Run the following commands from the repository root.

### Video-Claw

Video-Claw requires its backend service to be running:

```bash
cd Video-Claw/backend
python api_server.py
```

In another terminal:

```bash
cd Video-Claw
bash batch_run.sh
```

### MM-StoryAgent

```bash
cd MM-StoryAgent
bash batch_run.sh
```

The launcher generates a model configuration for each novel and invokes `run.py`.

### MovieAgent

```bash
cd MovieAgent
bash batch_run.sh
```

The launcher first prepares the MovieScript and character portraits and then executes the planning and rendering stages.

### VGoT

```bash
cd VGoT
bash batch_run.sh
```

The launcher invokes `scripts/videogen_of_thought_wan.py` for each novel.

### ViMax

```bash
cd ViMax
bash batch_run.sh
```

The launcher invokes the retained `Script2VideoPipeline` for each input novel.

## Reproduction Scope

- This repository is not self-contained without external dependencies, model weights, and API access.
- Generated videos and intermediate artifacts are written to the locations configured in the launcher scripts and are not part of this code release.
- Several original generative backends are replaced by a unified Gemini/Wan-based setting. The implementations should therefore be interpreted as framework-level reproductions rather than exact replications of the complete model stacks reported in the original papers.
- The reproduced systems retain different planning granularities, audio branches, shot counts, and completion criteria. These factors should be normalized before a strictly controlled quantitative comparison.
- For portability, replacing hard-coded paths with environment variables or command-line arguments is recommended.

## Acknowledgment

This repository builds upon the official implementations of Video-Claw, MM-StoryAgent, MovieAgent, VideoGen-of-Thought, and ViMax. Please refer to the original projects and papers for complete methodological descriptions, licenses, and citation information.
