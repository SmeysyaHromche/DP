# DP

GENERATION
python3 -m scripts.veri_test2_conv -f /home/xkukht01/Dev/DP/doc/veri_test2.txt -t /home/xkukht01/Dev/DP/test_data -d /home/xkukht01/Dev/DP/.data/wav -n 5

VERIFICATION
python3 -m scripts.veri_one_to_one -f /home/xkukht01/Dev/DP/doc/veri_test2.txt -t /home/xkukht01/Dev/DP/test_2 -d /home/xkukht01/Dev/DP/.data/wav -n 5

python3 -m scripts.veri_one_to_mixed -f /home/xkukht01/Dev/DP/test_data/mixing_log.csv -t /home/xkukht01/Dev/DP/test_2 -d /home/xkukht01/Dev/DP/.data/wav -n 5

python3 -m scripts.veri_one_to_custom_diarization -f /home/xkukht01/Dev/DP/test_data/mixing_log.csv -t /home/xkukht01/Dev/DP/test_2 -d /home/xkukht01/Dev/DP/.data/wav -n 5

python3 -m scripts.veri_one_to_diarizen -f /home/xkukht01/Dev/DP/test_data/mixing_log.csv -t /home/xkukht01/Dev/DP/test_2 -d /home/xkukht01/Dev/DP/.data/wav -l /home/xkukht01/Dev/DP/test_2/tmp -n 5