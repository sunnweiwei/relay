#!/bin/bash
cd /workspace && tar czf /logs/verifier/submission.tar.gz --exclude=./executable --exclude=./.git --exclude=./stream .
echo 0 > /logs/verifier/reward.txt
