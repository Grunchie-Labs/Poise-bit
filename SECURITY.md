# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.4.x   | Yes       |
| < 0.4   | No        |

## Reporting a Vulnerability

If you discover a security vulnerability in Pbit, please report it responsibly:

1. **Do not** open a public issue
2. Email security@grunchielabs.example.invalid with:
   - Description of the vulnerability
   - Steps to reproduce
   - Potential impact
   - Suggested fix (if any)

We will acknowledge receipt within 48 hours and provide a detailed response
within 7 days, including our assessment and planned fix timeline.

## Security Considerations

Pbit is a numerical optimization library. Key security considerations:

- **No network access**: The library does not make network requests
- **No file system access**: Except for explicit user-called export functions
- **No code execution**: The library does not execute arbitrary code
- **Deterministic RNG**: All randomness uses SHA256-derived seeds, not system entropy
- **Input validation**: All public APIs validate inputs and reject NaN/Inf

## Best Practices for Users

- Validate inputs before passing to optimizers
- Use `clip` parameter in Experiment to prevent gradient explosion
- Use `seed` parameter for reproducible results
- Do not use `constructor_rng(None)` in production if reproducibility is required
