"""ICAD — preprocessing pipeline for intracranial aneurysm detection from CTA.

Modules
-------
config       all paths and parameters
classes      the 13 aneurysm locations and their ids
io_utils     file finding, JSON, logging, NIfTI load/save
geometry     voxel ↔ world maths and the isotropic grid affine
dicom_utils  DICOM inspection, slice filtering, dcm2niix / gdcmconv
conversion   one DICOM series → one RAS NIfTI          (step 1)
annotations  CSV loading, pixel → NIfTI voxel mapping  (step 1)
qc           automatic quality flags                    (step 1)
vessels      Frangi vesselness and vessel mask          (step 3)
patches      patch cropping and negative mining         (step 6)
"""
