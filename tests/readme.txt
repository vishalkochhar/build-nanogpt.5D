1) In all these tests, we first run a setup program that will run through non-data parallel version and record module parameters, gradients, input and outputs into output files (runStates.pt, checkpoint.pt)
 
First run:

        python setup.py

2) Then, we can run the dataparallel test. This tests TP, CP, DP, PP etc (see settings in runSettings_*.json). 

    torchrun --nproc_per_node=4 test.py runSettings_*.py
    python test.py  (run in non dataparallel mode) 

The dataparallel results should match the results from setup.py.

3) To run the tests, make sure the root project directory is in PYTHONPATH.
