# Privacy audit report

December 17, 2026. Every file in the repository was searched as raw bytes. The Blender file was decompressed first and searched twice, the second time with zero bytes removed.

| Searched for | Result |
| --- | --- |
| Windows login name, computer name | None |
| Personal e-mail address, any other e-mail address | None |
| Local folder paths in scripts, documents, scene, images, audio and video | None |
| Access tokens, API keys, private keys | None |
| EXIF and text metadata in images | None |
| Commit author and committer | Public handle with a GitHub noreply address |

**Found and removed before release:** the uncompressed scene contained leftover fragments of text in unused memory, including local paths. They were overwritten with zeros. The scene was then reopened, stepped through all frames and rendered again, with the results given in the [validation report](VALIDATION_REPORT.md).

There are no archives in the repository. The search covers the patterns above and cannot prove that no other personal detail exists.
