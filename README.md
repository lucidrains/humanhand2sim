## humanhand2sim (wip)

Implementation of HumanHand2Sim — bimanual dexterous human-to-sim retargeting, parallel Metal GPU reinforcement learning, audio-grounded system identification, and recursive real-to-sim refinement.

## Usage

```python
from humanhand2sim.audio import AudioReconstructionJudge, CQTTranscriber

# any continuous / percussive audio reconstruction target (drums, foley, synth)

judge = AudioReconstructionJudge(audio_ref, sr = 22050)
result = judge.evaluate_audio(audio_robot)

# or any pitched / fretless instrument (guitar, cello, violin, piano, ...)

judge = AudioReconstructionJudge(
    audio_ref,
    sr = 22050,
    midi_base = 40,
    n_bins = 48,
    target_events = events,
    transcriber = CQTTranscriber(check_intonation = True, return_cents = True)
)
```

## Experiments

### Piano

Beethoven — *Für Elise*

<a href="./assets/piano_human2sim_3panel_audio.mp4"><img src="./assets/piano_human2sim_3panel_audio.webp" width="720px"></img></a>

```bash
$ uv run train_shadow_piano.py
```

### Violin

Vivaldi — *Four Seasons: Spring*

<a href="./assets/violin_human2sim_3panel_audio.mp4"><img src="./assets/violin_human2sim_3panel_audio.webp" width="720px"></img></a>

```bash
$ uv run train_shadow_violin.py
```

### Clarinet

Handel — *Music for the Royal Fireworks: La Réjouissance*

<a href="./assets/clarinet_human2sim_3panel_audio.mp4"><img src="./assets/clarinet_human2sim_3panel_audio.webp" width="720px"></img></a>

```bash
$ uv run train_shadow_clarinet.py
```

### Classical Guitar

J.S. Bach — *Bourrée in B minor (BWV 1002)*

<a href="./assets/guitar_human2sim_3panel_audio.mp4"><img src="./assets/guitar_human2sim_3panel_audio.webp" width="720px"></img></a>

```bash
$ uv run train_shadow_guitar.py
```

## Citations

```bibtex
@misc{persimlabs2026dexterous,
    title   = {Dexterous Intelligence from Human Experience},
    author  = {{Persim Labs}},
    year    = {2026},
    url     = {https://persimlabs.ai/blog/announcement/}
}
```

```bibtex
@article{acp2026humanoid,
    title   = {Humanoid Mobility via Attention-based Contacts},
    author  = {He, Junzhe and Wen, Kehan and Zhang, Chong and Schwarke, Clemens and
               Zhang, Zewei and Qu, Kaixian and Hu, Siyuan and M{\"u}ller, Matthias and
               Koltun, Vladlen and Hutter, Marco},
    journal = {arXiv preprint arXiv:2610.31608},
    year    = {2026}
}
```

```bibtex
@misc{liao2026supermimicscalinghumanoidwholebody,
    title   = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
    author  = {Qiayuan Liao and Yiyang Shao and Junfeng Long and Kevin Zakka and Roberto Horowitz and Pieter Abbeel and Koushil Sreenath},
    year    = {2026},
    eprint  = {2610.28480},
    archivePrefix = {arXiv},
    primaryClass = {cs.RO},
    url     = {https://arxiv.org/abs/2610.28480},
}
```

```bibtex
@inproceedings{vanhasselt2016popart,
    title     = {Learning values across many orders of magnitude},
    author    = {Hado van Hasselt and Arthur Guez and Matteo Hessel and Volodymyr Mnih and David Silver},
    booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
    volume    = {29},
    pages     = {4287--4295},
    year      = {2016},
    eprint    = {1602.07714},
    archivePrefix = {arXiv},
    primaryClass = {cs.LG},
    url       = {https://arxiv.org/abs/1602.07714},
}
```
