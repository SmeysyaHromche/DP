# DP

GENERATION
python3 -m scripts.veri_test2_conv -f /home/xkukht01/Dev/DP/doc/veri_test2.txt -t /home/xkukht01/dp_data/mixed -d /home/xkukht01/Dev/DP/.data/wav

VERIFICATION
python3 -m scripts.veri_one_to_one -f /home/xkukht01/Dev/DP/doc/veri_test2.txt -t /home/xkukht01/Dev/DP/.data/output -d /home/xkukht01/Dev/DP/.data/wav

python3 -m scripts.veri_one_to_mixed -f /home/xkukht01/dp_data/mixed/mixing_log.csv -t /home/xkukht01/Dev/DP/.data/output -d /home/xkukht01/Dev/DP/.data/wav

python3 -m scripts.veri_one_to_many -f /home/xkukht01/dp_data/mixed/mixing_log.csv -t /home/xkukht01/Dev/DP/.data/output -d /home/xkukht01/Dev/DP/.data/wav

python3 -m scripts.veri_one_to_custom_diarization -f /home/xkukht01/dp_data/mixed/mixing_log.csv -t /home/xkukht01/Dev/DP/.data/output -d /home/xkukht01/Dev/DP/.data/wav

python3 -m scripts.veri_one_to_diarizen -f /home/xkukht01/dp_data/mixed/mixing_log.csv -t /home/xkukht01/Dev/DP/.data/output -d /home/xkukht01/Dev/DP/.data/wav -l /home/xkukht01/dp_data/tmp

EVALUATE

python3 -m scripts.evaluate_models /home/xkukht01/Dev/test/DP/configs/evaluate_models_config.yaml