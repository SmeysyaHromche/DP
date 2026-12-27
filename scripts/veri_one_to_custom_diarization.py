from pathlib import Path
from src.data import AudioSamples, audio_utilisator, SpeakerSpeachId
from src.model import BaseLineModel

import argparse
import pandas as pd
import json

def arg_parse() -> tuple[Path, Path, Path, int, str]:
    parser = argparse.ArgumentParser(description="File processing script")

    parser.add_argument(
        "-f", "--source",
        type=Path,
        required=True,
        help="Path to the source file"
    )

    parser.add_argument(
        "-t", "--target",
        type=Path,
        required=True,
        help="Path to the target directory"
    )

    parser.add_argument(
        "-d", "--data",
        type=Path,
        required=True,
        help="Path to the data directory"
    )

    parser.add_argument(
        "-n",
        type=int,
        default=None,
        help="Optional integer parameter"
    )

    parser.add_argument(
        "-g", "--gpu",
        type=str,
        default=None,
        help="ID of GPU device"
    )

    args = parser.parse_args()

    source = args.source
    target = args.target
    data = args.data
    n = args.n
    gpu = args.gpu

    if not source.is_file():
        parser.error(f"Source file does not exist: {source}")

    target.mkdir(parents=True, exist_ok=True)

    return source, target, data, n, gpu

# TODO: orig indexes
def veri_one_to_custom_diarization(
    df_source: pd.DataFrame, 
    path_to_data:Path, 
    n:int|None,
    gpu:str|None
) -> pd.DataFrame:
    df_source = df_source if n is None else df_source.sample(n=n)

    device = gpu if gpu is not None else BaseLineModel.DEFAULT_MODEL_DEVICE

    model = BaseLineModel(model_device=device)
    
    scores = pd.DataFrame({
        "enroll": pd.Series(dtype="string"),
        "target": pd.Series(dtype="string"),
        "mixed": pd.Series(dtype="string"),
        "orig_score": pd.Series(dtype="float64"),
        "score": pd.Series(dtype="float64"),
        "speaker_with_max_score": pd.Series(dtype="string"),
        "max_score": pd.Series(dtype="float64"),
        "diarization_log": pd.Series(dtype="string"),
        "target_status": pd.Series(dtype="int64"),
        "target_status_msg": pd.Series(dtype="string"),
        "max_score_status": pd.Series(dtype="int64"),
        "max_score_speaker_status_msg": pd.Series(dtype="string")
    })

    max_id_iteration = len(df_source)

    for actual_id_iteration, (_, row) in enumerate(df_source.iterrows(), start=1):
        print(f"\r{actual_id_iteration}/{max_id_iteration}", end="", flush=True)
        
        orig_score, enroll, target, mixed, path_to_diarization_log = row[["score", "enroll", "target", "mixed", "diarization_log"]]
        enroll = path_to_data / Path(enroll)
        target = path_to_data / Path(target)
        mixed = Path(mixed)
        path_to_diarization_log = Path(path_to_diarization_log)

        enroll_speach = AudioSamples.load(enroll)

        mixed_speach = AudioSamples.load(mixed)

        with open(path_to_diarization_log, "r", encoding="utf-8") as f:
            diarization_log = json.load(f)
        target_speach_id = SpeakerSpeachId(target)

        cleaned_speach = audio_utilisator.clean_conversation_from_overleap(mixed_speach, diarization_log)
        speaches = audio_utilisator.split_conversation_by_speakers(cleaned_speach)

        max_score = BaseLineModel.NEG_INF_SCORE
        speaker_with_max_score = ""
        target_speaker_score = BaseLineModel.ZERO_SCORE

        max_score_status = BaseLineModel.BASELINE_SPEAKER_NOT_FOUND
        max_score_status_msg = model.get_msg_of_status(max_score_status)
        target_speaker_status = BaseLineModel.BASELINE_SPEAKER_NOT_FOUND
        target_speaker_status_msg = model.get_msg_of_status(target_speaker_status)

        for speach in speaches:
            score, status = model.score_two_speakers_samples(enroll_speach, speaches[speach])
            status_msg = model.get_msg_of_status(status)

            if max_score < score and status == BaseLineModel.BASELINE_INFERENCE_OK:
                max_score = score
                speaker_with_max_score = speach
                max_score_status = status
                max_score_status_msg = status_msg
            if target_speach_id.get() == speach:
                target_speaker_score = score
                target_speaker_status = status
                target_speaker_status_msg = status_msg

        if max_score == BaseLineModel.NEG_INF_SCORE:
            max_score = BaseLineModel.ZERO_SCORE

        scores.loc[len(scores)] = [
            str(enroll), 
            str(target),
            str(mixed), 
            orig_score, 
            target_speaker_score, 
            speaker_with_max_score, 
            max_score,
            str(path_to_diarization_log),
            target_speaker_status,
            target_speaker_status_msg,
            max_score_status,
            max_score_status_msg
        ]

    return scores

source, target, data, n, gpu = arg_parse()

veri_test2_mixed = audio_utilisator.read_mixed_csv(source)

print("Start verification ...", end="\n\n")


scores = veri_one_to_custom_diarization(veri_test2_mixed, data, n, gpu)

print("\nVerification was completed successfully", end="\n\n")

target = target / Path("veri_one_to_custom_diarization.csv")
scores.to_csv(target)
print(f"Output log: {str(target)}", end="\n\n")
