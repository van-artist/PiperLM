#!/bin/bash
mkdir -p prof

hipprof -d ./prof --hip-trace ./muduo data/stories110M.bin data/tokenizer.bin data/test_input.txt

