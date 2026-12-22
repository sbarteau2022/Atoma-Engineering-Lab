#!/bin/bash
S=/private/tmp/claude-501/s/979507835553/scratchpad
bash $S/time1.sh ~/wdo-mtest/ts1a-9549b0c/timing 3 C/A,C/B,D/C,P/C "A|--overlap on --step-program off" "B|--overlap off --step-program off" "C|--overlap off --step-program compiled" "D|--overlap off --step-program fused" "P|--overlap off --step-program compiled --math pinned"
