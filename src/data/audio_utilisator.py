from .audio_samples import AudioSamples
from .conversation_config import ConversationConfig
from .speaker_id import SpeakerSpeachId
from collections import defaultdict
from pathlib import Path
from typing import Generator
import copy
import numpy as np
import pandas as pd
import random
import json
import numpy as np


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

def give_conv_from_vari_test2_txt(
        veri_test2_txt:Path,
        trg_dir:Path,
        dir_with_data:Path,
        n_conv:int|None,
        conv_config:ConversationConfig=ConversationConfig()
) -> Generator[tuple[AudioSamples, list[Path]], None, None]:
    df = read_source_txt(veri_test2_txt)
    yield from give_conv_from_vari_test2(df, trg_dir, dir_with_data, n_conv, conv_config)

def give_conv_from_vari_test2(
        df:pd.DataFrame,
        trg_dir:Path,
        dir_with_data:Path,
        n_conv:int|None,
        conv_config:ConversationConfig=ConversationConfig(),
) -> Generator[tuple[AudioSamples, list[Path]], None, None]:
    df = df.sample(n=n_conv, replace=False) if n_conv is not None else df
    speakers = [SpeakerSpeachId(p.resolve()) for p in dir_with_data.rglob("*.wav") if p.is_file()]

    for _, row in df.iterrows():
        enroll_speach, speaker1_speach = row[["file1", "file2"]]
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

        yield conversation, speach_paths

def give_conv_for_random_speaker_from_veri_test2_txt(
        veri_test2_txt:Path,
        output_dir:Path,
        dir_with_data:Path, 
        k_oponents:int=1,
        include_trg:bool=False,
        conv_config:ConversationConfig=ConversationConfig()
    ) -> tuple[AudioSamples, list[str]] | None:
    df_veri_test2 = read_source_txt(veri_test2_txt)
    return give_conv_for_random_speaker_from_vari_test2(
        output_dir=output_dir,
        df_veri_test2=df_veri_test2,
        dir_with_data=dir_with_data,
        k_oponents=k_oponents,
        include_trg=include_trg,
        conv_config=conv_config
    )

def give_conv_for_random_speaker_from_vari_test2(
        output_dir:Path,
        df_veri_test2:pd.DataFrame,
        dir_with_data:Path, 
        k_oponents:int=1,
        include_trg:bool=False,
        conv_config:ConversationConfig=ConversationConfig()
    ) -> tuple[AudioSamples, list[str]]  | None:
    
    random_speaker_id = SpeakerSpeachId(df_veri_test2["file1"].sample(n=1).iloc[0])
    
    speakers_for_conv = give_oponents_for_speaker(
        trg_speaker_id=random_speaker_id, 
        k=k_oponents, 
        df=df_veri_test2,
        include_trg=include_trg
    )
    speakers_for_conv.append(random_speaker_id)
    speakers_for_conv = [dir_with_data / Path(speaker_id.get()) for speaker_id in speakers_for_conv]
    samples_of_speakers_for_conv = AudioSamples.load_all_from_list(speakers_for_conv)

    speakers_ids = []
    for sample in samples_of_speakers_for_conv:
        sample.id = SpeakerSpeachId(str(Path(*Path(sample.path).parts[-3:])))
        speakers_ids.append(sample.id)
    
    output_path, output_diarization_log_path = create_audio_and_diarization_log_paths_based_on_speakers(output_dir, speakers_ids)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_diarization_log_path.parent.mkdir(parents=True, exist_ok=True)

    conv_config = ConversationConfig(overleap_probability=0.45)

    conversation = generate_simulation_of_conversaion(
        samples_of_speakers_for_conv,
        output_path, 
        output_diarization_log_path,
        conv_config
    )

    return conversation, speakers_for_conv

def create_audio_and_diarization_log_paths_based_on_speakers(output_dir:Path, speakers_ids:list[SpeakerSpeachId], extantion:str="wav") -> tuple[str, str]:
    generate_name_of_conversation = merge_speakers_ids_to_one_string(speakers_ids, extantion)

    output_path = output_dir / Path(f"{generate_name_of_conversation}.{extantion}")
    output_diarization_log_path = output_dir / Path(f"{generate_name_of_conversation}.json")

    return output_path, output_diarization_log_path

def merge_speakers_ids_to_one_string(speakers_ids:list[SpeakerSpeachId], extantion:str="wav") -> str:
    merge = ""
    for speaker_id in speakers_ids:
        merge = f"{merge}_speaker_{speaker_id.id}_{speaker_id.session}_{speaker_id.audio.replace(f".{extantion}", "")}_"
    return merge

def give_speakers_speachs_for_conv(
        enroll_speach: SpeakerSpeachId,
        speaker1_speach: SpeakerSpeachId,
        speakers_speaches: list[SpeakerSpeachId],
        k_opponents: int = 2,
        include_enroll:bool=False
    ) -> list[SpeakerSpeachId]:
    if k_opponents < 2:
        raise ValueError("k must be >= 1")

    exluced_speakers_speaches = [speaker1_speach]
    if not include_enroll:  # TODO: insert enroll by hand
        exluced_speakers_speaches.append(enroll_speach)
    
    exluced_speakers_speaches = set(exluced_speakers_speaches)

    available_speakers_speaches = [x for x in speakers_speaches if x.id not in exluced_speakers_speaches]

    selected_speakers_speaches = random.sample(available_speakers_speaches, k=k_opponents-1)
    selected_speakers_speaches.append(speaker1_speach)

    return selected_speakers_speaches

def give_oponents_for_speaker(
        trg_speaker_id: SpeakerSpeachId,
        path_to_source: str | Path=None,
        k: int = 1,
        df: pd.DataFrame | None = None,
        include_trg: bool = False,
    ) -> list[SpeakerSpeachId]:
    if k < 1:
        raise ValueError("k must be >= 1")

    if df is None:
        df = read_source_txt(path_to_source)

    candidates = df.loc[df["file1"] == trg_speaker_id.get()]

    if not include_trg:
        candidates = candidates.loc[candidates["label"] != 1]

    n = min(k, len(candidates))

    selected = candidates.sample(n=n)

    opponent_ids = [SpeakerSpeachId(value) for value in selected["file2"]]

    if len(opponent_ids) < k:
        print(f"Warning: requested {k} speakers, but found {len(opponent_ids)}")

    return opponent_ids

def generate_simulation_of_conversaion(
        speakers: list[AudioSamples], 
        path:str, 
        output_diarization_log_path:str,
        conv_config: ConversationConfig = ConversationConfig()
    ) -> AudioSamples | None:
    assert path
    assert conv_config and isinstance(conv_config, ConversationConfig)
    check_list_of_samples(speakers)

    if not speakers:
        return None, []
    sr = speakers[0].sr

    # (start_sample, audio)
    timeline = []

    actual_speaker = None
    successor_speaker = None

    current_time = 0

    while True:
        available_speakers = [sp for sp in speakers if sp.pointer < len(sp.data)]

        if not available_speakers:
            break

        if successor_speaker in available_speakers:
            actual_speaker = successor_speaker
        else:
            candidates = [sp for sp in available_speakers if sp is not actual_speaker]

            actual_speaker = random.choice(candidates if candidates else available_speakers)

        candidates = [sp for sp in available_speakers if sp is not actual_speaker]
        successor_speaker = random.choice(candidates) if candidates else None
        actual_speak_window_duration = int(
            random.lognormvariate(
                mu=conv_config.speaker_duration_mu, 
                sigma=conv_config.speaker_duration_sigma
            ) * sr
        )

        remaining = len(actual_speaker.data) - actual_speaker.pointer

        window_size = min(max(1, actual_speak_window_duration), remaining)

        start = actual_speaker.pointer
        end = start + window_size

        fragment = actual_speaker.data[start:end].copy()

        timeline.append((current_time, fragment, actual_speaker.id))

        actual_speaker.pointer = end

        fragment_end = current_time + window_size

        if successor_speaker is not None:

            if random.random() < conv_config.overleap_probability:

                overlap_percent = random.uniform(
                    conv_config.overleap_percnet_start,
                    conv_config.overleap_percent_end
                )

                overlap_duration = int(window_size * overlap_percent)

                #overlap_duration = min(overlap_duration, int(2 * sr))

                current_time = (fragment_end - overlap_duration)

            else:  # or pause
                pause_duration = int(
                    random.gammavariate(
                        alpha=conv_config.overleap_gammavariate_alpha, 
                        beta=conv_config.overleap_gammavariate_beta
                    ) * sr
                )

                current_time = fragment_end + pause_duration

        else:
            current_time = fragment_end

    if not timeline:
        return None, []

    total_length = max(start + len(fragment) for start, fragment, _ in timeline)

    result = np.zeros(total_length, dtype=np.float32)

    diarization_log = []
    for start, fragment, speaker_id in timeline:
        end = start + len(fragment)
        result[start:end] += fragment
        diarization_log.append({"start": start / sr, "end": end / sr, "speaker_id": speaker_id.get()})

    diarization_log = {
        "speakers": [speaker.id.get() for speaker in speakers],
        "diarization": diarization_log 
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
    
    check_two_samples(audioSamples1, audioSamples2)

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

def check_two_samples(audioSamples1:AudioSamples, audioSamples2:AudioSamples) -> None:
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
            check_two_samples(sp1, sp2)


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
