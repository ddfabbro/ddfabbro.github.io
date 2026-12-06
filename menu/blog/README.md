# Blog posts from Jupyter notebooks

Edit the notebooks in the sibling [ipython_tutorial](https://github.com/ddfabbro/ipython_tutorial) and [face-registration](https://github.com/ddfabbro/face-registration) repositories. The website’s Markdown posts and figures are generated from those files.

Run these commands from the website repository root.

```sh
ruby _scripts/export_notebooks.rb
ruby _scripts/export_notebooks.rb --check
bundle exec jekyll serve
```

The first command writes the posts to `menu/blog/` and extracts saved figures to `assets/images/notebooks/`. The check reports outdated files without writing them. The exporter reads the outputs already saved in the notebooks without executing their code. For a plain Markdown export outside the site, Jupyter also provides `jupyter nbconvert --to markdown notebook.ipynb`.

Post dates come from the first Git commit that added each notebook. Keep the full history in both repositories when generating the Blog. A new notebook gets a date after its first commit.

To add a post, save the notebook in `ipython_tutorial/my_notebooks/` or `face-registration/examples/`. Start with a Markdown cell containing only the post heading, such as `# My Post`. Add a `blog` entry to the notebook metadata.

```json
{
  "blog": {
    "slug": "my-post",
    "description": "A short description of the post."
  }
}
```

For descriptive figure text, set `blog.figure_alt` in the code cell’s metadata to an array with one description per saved figure. Regenerate the post and add its link to the [Blog index](index.md).
