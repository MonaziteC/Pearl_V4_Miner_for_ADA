# Ada 319 Windows transfer A/B

Use A-control and B-transfer separately. Both include byte-identical existing Windows host and loader
executables. The only changed binary is the payload DLL in B-transfer. It contains the reviewed
combined host transfer patch from 7c86b39. No configuration, wallet, endpoint or launcher is provided.

Use your existing Windows configuration and the same arguments and conditions for both directories.
Do not switch DLLs while the program is running. Report startup/refresh and steady-state separately:
the cold-buffer change removes one refresh-time copy, not a copy from every group. The experiment
has no measured performance gain until you compare actual runs.

The included provenance.json records executable hashes and static GPU code/resource/SASS identity as
well as ABI and no-computation loader checks. GitHub Actions did not run the workload or connect to
any service on your behalf.
