from .audio_samples import AudioSamples
from .conversation_config import ConversationConfig
from .speaker_id import SpeakerSpeachId
from .veri_test2_model import VeriTest2Model
from collections import defaultdict
from pathlib import Path
from typing import Generator
import copy
import math
import numpy as np
import pandas as pd
import random
import json


def split_conversation_by_speakers(samples: AudioSamples, diarization_log: dict[str, object] | None = None) -> dict[str, AudioSamples]:
    assert samples is not None

    diarization_log = diarization_log if diarization_log is not None else samples.diarization_log
    assert diarization_log is not None

    sr = samples.sr
    total = len(samples.data)
    diarization = diarization_log["diarization"]

    speakers = defaultdict(list)

    for d in diarization:
        start = max(0, min(total, int(d["start"] * sr)))
        end = max(0, min(total, int(d["end"] * sr)))

        if end > start:
            speakers[d["speaker_id"]].append((start, end))

    events = []
    for speaker, intervals in speakers.items():
        for start, end in sorted(intervals):
            events.append((start, 1, speaker))
            events.append((end, -1, speaker))
    events.sort()

    overlaps = []
    active = defaultdict(int)
    overlap_start = None

    for time, delta, speaker in events:
        before = sum(count > 0 for count in active.values())
        active[speaker] += delta
        after = sum(count > 0 for count in active.values())

        if before < 2 and after >= 2:
            overlap_start = time

        elif before >= 2 and after < 2:
            overlaps.append((overlap_start, time))
            overlap_start = None

    result = {}
    for speaker, intervals in speakers.items():
        chunks = []

        for start, end in sorted(intervals):
            pointer = start

            for overlap_start, overlap_end in overlaps:
                if overlap_end <= pointer:
                    continue

                if overlap_start >= end:
                    break

                if overlap_start > pointer:
                    chunks.append(samples.data[pointer:min(overlap_start, end)])

                pointer = max(pointer, overlap_end)

                if pointer >= end:
                    break

            if pointer < end:
                chunks.append(samples.data[pointer:end])

        data = np.concatenate(chunks, axis=0) if chunks else samples.data[:0].copy()

        result[speaker] = AudioSamples(data=data, sr=sr)

    return result

def clean_conversation_from_overleap(samples: AudioSamples, diarization_log:dict[str, object]|None=None) -> AudioSamples:
    assert samples is not None

    diarization_log = diarization_log if diarization_log is not None else samples.diarization_log
    assert diarization_log is not None

    sr = samples.sr
    total = samples.data.shape[0]
    diarization = diarization_log["diarization"]

    # Sweep Line
    events = []

    for d in diarization:
        start, end = d["start"], d["end"]

        if end <= start:
            continue

        events.append((start, 1))
        events.append((end, -1))

    events.sort()

    overlaps = []
    active = 0
    overlap_start = None

    for time, delta in events:
        prev_active = active
        active += delta

        if prev_active < 2 and active >= 2:
            overlap_start = time

        elif prev_active >= 2 and active < 2:
            overlaps.append((overlap_start, time))
            overlap_start = None

    removed = []

    for start, end in overlaps:
        start_idx = max(0, min(total, int(np.floor(start * sr))))
        end_idx = max(0, min(total, int(np.ceil(end * sr))))

        if end_idx > start_idx:
            removed.append((start_idx, end_idx))

    merged = []

    for start, end in removed:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    # (original_start, original_end, new_start)
    kept = []
    pointer = 0
    new_pointer = 0

    for start, end in merged:
        if start > pointer:
            kept.append((pointer, start, new_pointer))
            new_pointer += start - pointer

        pointer = end

    if pointer < total:
        kept.append((pointer, total, new_pointer))

    chunks = [samples.data[start:end] for start, end, _ in kept]

    new_data = np.concatenate(chunks, axis=0) if chunks else samples.data[:0].copy()

    new_diarization = []

    for d in diarization:
        start_idx = max(0, min(total, int(np.floor(d["start"] * sr))))
        end_idx = max(0, min(total, int(np.ceil(d["end"] * sr))))

        for keep_start, keep_end, new_start in kept:
            segment_start = max(start_idx, keep_start)
            segment_end = min(end_idx, keep_end)

            if segment_end <= segment_start:
                continue

            new_d = copy.deepcopy(d)
            new_d["start"] = (new_start + segment_start - keep_start) / sr
            new_d["end"] = (new_start + segment_end - keep_start) / sr

            new_diarization.append(new_d)

    new_diarization.sort(key=lambda d: (d["start"], d["end"]))

    new_log = copy.deepcopy(diarization_log)
    new_log["diarization"] = new_diarization

    result = samples.copy()
    result.data = new_data
    result.diarization_log = new_log

    return result


def save_diarization_log(diarization_log: dict[str, object], path:Path):
    assert diarization_log
    assert path
    
    with open(path, mode="w", encoding="utf-8") as f:
        json.dump(diarization_log, f, indent=2)

def get_speaches_from_dir(dir:Path) -> list[SpeakerSpeachId]:
    return [SpeakerSpeachId(p.resolve()) for p in dir.rglob("*.wav") if p.is_file()]

def read_source_txt(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        names=["label", "file1", "file2"],
        dtype={
            "label": int,
            "file1": str,
            "file2": str,
        },
    )

def read_mixed_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        header=0,
        usecols=["score", "enroll", "target", "mixed", "diarization_log"],
        dtype={
            "score": "float64",
            "enroll": "string",
            "target": "string",
            "mixed": "string",
            "diarization_log": "string",
        },
    )

def give_conv_from_vari_test2_txt(
        veri_test2_txt:Path,
        trg_dir:Path,
        dir_with_data:Path,
        n_conv:int|None,
        conv_config:ConversationConfig=ConversationConfig()
) -> Generator[tuple[AudioSamples, list[Path], VeriTest2Model], None, None]:
    df = read_source_txt(veri_test2_txt)
    yield from give_conv_from_vari_test2(df, trg_dir, dir_with_data, n_conv, conv_config)

def give_conv_from_vari_test2(
        df:pd.DataFrame,
        trg_dir:Path,
        dir_with_data:Path,
        n_conv:int|None,
        conv_config:ConversationConfig=ConversationConfig(),
) -> Generator[tuple[AudioSamples, list[Path], VeriTest2Model], None, None]:
    df = df.sample(n=n_conv, replace=False) if n_conv is not None else df
    speakers = get_speaches_from_dir(dir_with_data)

    for _, row in df.iterrows():
        score, enroll_speach, speaker1_speach = row[["label", "file1", "file2"]]
        veri_test2_model = VeriTest2Model(score, enroll_speach, speaker1_speach)
        enroll_speach, speaker1_speach = SpeakerSpeachId(enroll_speach), SpeakerSpeachId(speaker1_speach)

        speakers_speaches_for_conv = give_speakers_speachs_for_conv(
            enroll_speach, 
            speaker1_speach,
            speakers, 
            conv_config.k_opponents, 
            conv_config.include_trg
        )
        speach_paths = [dir_with_data / Path(speaker_id.get()) for speaker_id in speakers_speaches_for_conv]
        samples_of_speakers_for_conv = AudioSamples.load_all_from_list(speach_paths)

        speakers_ids = []
        for sample in samples_of_speakers_for_conv:
            sample.id = SpeakerSpeachId(sample.path)
            speakers_ids.append(sample.id)
        
        output_path, output_diarization_log_path = create_audio_and_diarization_log_paths_based_on_speakers(trg_dir, speakers_ids)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_diarization_log_path.parent.mkdir(parents=True, exist_ok=True)

        conversation = generate_simulation_of_conversaion(
            samples_of_speakers_for_conv,
            output_path, 
            output_diarization_log_path,
            conv_config
        )

        yield conversation, speach_paths, veri_test2_model

def create_audio_and_diarization_log_paths_based_on_speakers(output_dir:Path, speakers_ids:list[SpeakerSpeachId], extantion:str="wav") -> tuple[str, str]:
    generate_name_of_conversation = merge_speakers_ids_to_one_string(speakers_ids, extantion)

    output_path = output_dir / Path(f"{generate_name_of_conversation}.{extantion}")
    output_diarization_log_path = output_dir / Path(f"{generate_name_of_conversation}.json")

    return output_path, output_diarization_log_path

def merge_speakers_ids_to_one_string(speakers_ids:list[SpeakerSpeachId], extantion:str="wav") -> str:
    merge = ""
    for speaker_id in speakers_ids:
        audio_name = speaker_id.audio.replace(f".{extantion}", "")
        merge = f"{merge}_speaker_{speaker_id.id}_{speaker_id.session}_{audio_name}_"
    return merge

def give_speakers_speachs_for_conv(
    enroll_speach: SpeakerSpeachId,
    speaker1_speach: SpeakerSpeachId,
    speakers_speaches: list[SpeakerSpeachId],
    k_opponents: int = 2,
    include_enroll: bool = False
) -> list[SpeakerSpeachId]:

    if k_opponents < 2:
        raise ValueError("k_opponents must be >= 2")

    excluded_ids = {speaker1_speach.id}

    if not include_enroll:
        excluded_ids.add(enroll_speach.id)

    speeches_by_speaker = defaultdict(list)

    for speech in speakers_speaches:
        if speech.id not in excluded_ids:
            speeches_by_speaker[speech.id].append(speech)

    selected_ids = random.sample(list(speeches_by_speaker.keys()), k=k_opponents - 1)

    selected_speeches = [
        random.choice(speeches_by_speaker[speaker_id])
        for speaker_id in selected_ids
    ]

    selected_speeches.append(speaker1_speach)

    return selected_speeches

def generate_simulation_of_conversaion(
    speakers: list[AudioSamples],
    path: str,
    output_diarization_log_path: str,
    conv_config: ConversationConfig | None = None,
) -> AudioSamples | None:

    if not speakers:
        return None

    if conv_config is None:
        conv_config = ConversationConfig()

    assert path
    assert isinstance(conv_config, ConversationConfig)

    check_list_of_samples(speakers)

    sr = speakers[0].sr

    # Validate input audio
    if sr <= 0 or any(sp.sr != sr for sp in speakers):
        raise ValueError("Invalid or inconsistent sample rates")

    if any(sp.data.ndim != 1 for sp in speakers):
        raise ValueError("Only mono audio is supported")

    rng = random.Random(conv_config.random_seed)

    speaker_ids = [sp.id.get() for sp in speakers]

    if len(set(speaker_ids)) != len(speaker_ids):
        raise ValueError("Speaker IDs must be unique")

    pointers = {speaker_id: 0 for speaker_id in speaker_ids}

    # Last end position of each speaker
    speaker_end_times = {speaker_id: 0 for speaker_id in speaker_ids}

    # (start_sample, audio_fragment, speaker_id)
    timeline = []

    actual_speaker = None
    successor_speaker = None

    current_time = 0

    while True:
        available_speakers = [
            sp for sp in speakers
            if pointers[sp.id.get()] < len(sp.data)
        ]

        if not available_speakers:
            break

        # Select current speaker
        if any(sp is successor_speaker for sp in available_speakers):
            actual_speaker = successor_speaker
        else:
            candidates = [
                sp for sp in available_speakers
                if sp is not actual_speaker
            ]

            actual_speaker = rng.choice(candidates if candidates else available_speakers)

        # Select next speaker
        candidates = [
            sp for sp in available_speakers
            if sp is not actual_speaker
        ]

        successor_speaker = rng.choice(candidates) if candidates else None

        speaker_id = actual_speaker.id.get()

        # Generate turn duration
        actual_speak_window_duration = int(
            rng.lognormvariate(
                mu=conv_config.speaker_duration_mu,
                sigma=conv_config.speaker_duration_sigma
            ) * sr
        )

        remaining = len(actual_speaker.data) - pointers[speaker_id]

        window_size = min(max(1, actual_speak_window_duration), remaining)

        start = pointers[speaker_id]
        end = start + window_size

        fragment = actual_speaker.data[start:end].copy()

        # Prevent speaker self-overlap
        current_time = max(current_time, speaker_end_times[speaker_id])

        timeline.append((current_time, fragment, speaker_id))

        pointers[speaker_id] = end

        fragment_end = current_time + window_size

        speaker_end_times[speaker_id] = fragment_end

        if successor_speaker is not None:

            if rng.random() < conv_config.overleap_probability:

                overlap_percent = rng.uniform(
                    conv_config.overleap_percnet_start,
                    conv_config.overleap_percent_end
                )

                overlap_duration = int(window_size * overlap_percent)

                successor_remaining = (
                    len(successor_speaker.data)
                    - pointers[successor_speaker.id.get()]
                )

                overlap_duration = min(overlap_duration, successor_remaining)

                current_time = fragment_end - overlap_duration

            else:
                # Generate pause
                pause_duration = int(
                    rng.gammavariate(
                        alpha=conv_config.overleap_gammavariate_alpha,
                        beta=conv_config.overleap_gammavariate_beta
                    ) * sr
                )

                current_time = max(speaker_end_times.values()) + pause_duration

        else:
            current_time = fragment_end

    if not timeline:
        return None

    total_length = max(
        start + len(fragment)
        for start, fragment, _ in timeline
    )

    result = np.zeros(total_length, dtype=np.float32)

    diarization = []

    for start, fragment, speaker_id in timeline:

        end = start + len(fragment)

        result[start:end] += fragment

        diarization.append({
            "start": start / sr,
            "end": end / sr,
            "speaker_id": speaker_id
        })

    diarization.sort(
        key=lambda x: (x["start"], x["end"])
    )

    active_speakers = list(dict.fromkeys(
        segment["speaker_id"]
        for segment in diarization
    ))

    diarization_log = {
        "speakers": active_speakers,
        "diarization": diarization
    }

    peak = np.max(np.abs(result))

    if peak > 1.0:
        result /= peak

    return AudioSamples(
        data=result,
        sr=sr,
        path=path,
        path_to_diarization_log=output_diarization_log_path,
        diarization_log=diarization_log
    )

def concatenate_samples(samples:AudioSamples, path:str='') -> AudioSamples:
    check_list_of_samples(samples)

    new_audio = np.concatenate([audioSamples.data for audioSamples in samples])
    new_audio_sr = samples[0].sr

    return AudioSamples(new_audio, new_audio_sr, path)

def join_to_samples(audioSamples1:AudioSamples, audioSamples2:AudioSamples, path:str='', repeat_shorter:bool=False) -> AudioSamples:
    def preprocess_arg(data:np.ndarray, expected_len:int):
        assert len(data.shape) == 1
        data_len = data.shape[0]
        assert data_len <= expected_len

        if data_len == expected_len:
            return data
        
        missing_len = expected_len - data_len
        if repeat_shorter:
            repeats = (missing_len + data_len - 1) // data_len
            appendix = np.tile(data, repeats)[:missing_len]
            return np.concatenate((data, appendix))
        
        return np.pad(data, (0, missing_len))
    
    assert_check_two_samples(audioSamples1, audioSamples2)

    new_audio_len = max(audioSamples1.data.shape[0], audioSamples2.data.shape[0])
    new_audio_sr = audioSamples1.sr

    arg1 = preprocess_arg(audioSamples1.data, new_audio_len)
    arg2 = preprocess_arg(audioSamples2.data, new_audio_len)
    new_data = arg1 + arg2

    # cleapping, data should be in [-1, 1]
    peak = np.max(np.abs(new_data))
    # TODO: chack make norm. always
    if peak > 1.0:
        new_data /= peak

    return AudioSamples(new_data, new_audio_sr, path)

def assert_check_two_samples(audioSamples1:AudioSamples, audioSamples2:AudioSamples) -> None:
    assert audioSamples1 is not None and audioSamples1.is_correct_not_empty_sample()
    assert audioSamples2 is not None and audioSamples2.is_correct_not_empty_sample()
    assert audioSamples1.sr == audioSamples2.sr


def check_list_of_samples(samples:list[AudioSamples]) -> None:
    assert samples is not None

    cnt_of_speakers = len(samples)
    assert cnt_of_speakers >= 2

    for i, sp1 in enumerate(samples):
        for j, sp2 in enumerate(samples):
            if i == j:
                continue
            assert_check_two_samples(sp1, sp2)


def find_another_sample_of_speaker(speaker_id: SpeakerSpeachId, dir_with_data: Path, extantion:str="wav") -> Path | None:

    speaker_dir = dir_with_data / Path(speaker_id.id)
    original_session = speaker_dir / Path(speaker_id.session)
    original_audio = original_session / Path(speaker_id.audio)

    if not speaker_dir.is_dir():
        return None

    sessions = [p for p in speaker_dir.iterdir() if p.is_dir()]

    if len(sessions) > 1:
        sessions.remove(original_session)

    audios = [audio for session in sessions for audio in session.glob(f"*.{extantion}") if audio != original_audio]

    return random.choice(audios) if audios else None
