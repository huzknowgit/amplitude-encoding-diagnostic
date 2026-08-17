"""Check real, billed QPU usage for a job by id -- run this yourself, with your
own token in the environment, so it never passes through this session.

    python scripts/check_job_usage.py da1o30qein7c73bdlh30
"""
import os
import sys

from qiskit_ibm_runtime import QiskitRuntimeService

job_id = sys.argv[1]
token = os.environ.get("IBM_QUANTUM_TOKEN")
try:
    service = (
        QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
        if token else QiskitRuntimeService()
    )
except TypeError:
    service = QiskitRuntimeService(token=token) if token else QiskitRuntimeService()

job = service.job(job_id)
print("status:", job.status())
print("usage(partial=True): ", job.usage(partial=True), "seconds")
print("usage(partial=False):", job.usage(partial=False), "seconds")
try:
    print("metrics:", job.metrics())
except Exception as e:
    print("metrics() failed:", e)
