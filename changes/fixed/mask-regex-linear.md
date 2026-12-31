- Tokenizer: a very long run of letters, or of letters and dots, in a paragraph with an `@` or a URL took time quadratic
  in its length in the e-mail/URL search (3.4 s for 40,000 characters); it is now linear. The tokens are the same.
