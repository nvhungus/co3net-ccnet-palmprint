# Fusion Code baseline

Hand-crafted baseline from G. Lu, D. Zhang, W. K. Kong, and M. Wong,
"A palmprint authentication system," *Handbook of Biometrics*, ch. 9, 2008
(the book chapter analysed in Seminar 1).

Pipeline to implement in `fusion_code.py`:

1. Four zero-DC (mean-subtracted) Gabor filters at 0°, 45°, 90°, 135°.
2. Per pixel, keep the orientation with the largest response magnitude.
3. Quantise the phase of that response into 2 bits (signs of real and
   imaginary parts) + a validity mask.
4. Matching: masked normalised Hamming distance, minimum over ±2-pixel
   translations in x and y.

Output: `.npz` with `genuine` / `impostor` distances on the same test split
as the networks, evaluated with `scripts/evaluate.py`.
