#!/bin/bash
S=/private/tmp/claude-501/s/979507835553/scratchpad
bash $S/time1.sh ~/wdo-mtest/ts1a-9549b0c/step3 3 C/A,C/B,A/B "A|--overlap on --step-program off" "B|--overlap off --step-program off" "C|--overlap off --step-program compiled" || exit 1
bash $S/time1.sh ~/wdo-mtest/ts1c-9549b0c/step4 3 P/L "L|--overlap off --step-program compiled --math library" "P|--overlap off --step-program compiled --math pinned"
