Releasing
=========

OpenPinch has three GitHub Actions workflows:

``ci.yml``
   Validates every change. It runs on pull requests into ``develop`` and
   ``main``, on demand, and inside ``release.yml``. A merge into ``develop``
   runs no CI: the pull request's run is the check, so a breakage that only
   shows once branches are combined surfaces at release.
   Its final job is the only check branch rules need to require: it reports
   as **CI OK** for ``develop`` work and as **CI OK (main)** for pull requests
   into ``main`` and pushes to ``main``, which run the full profile.

``bump-version.yml``
   Runs after every push to ``develop``. If ``develop`` still carries the same
   version as ``main`` (the first merge after a release), it bumps the patch
   number and pushes the commit to ``develop`` with the deploy key in the
   ``VERSION_BUMP_DEPLOY_KEY`` secret (see `One-time repository settings`_).

``release.yml``
   Runs on every push to ``main``, or manually on ``main``. It runs ``ci.yml`` with the full profile
   and, when the project version is new, publishes the files that CI built.

Validation profiles
-------------------

.. list-table::
   :header-rows: 1

   * - Change
     - Lint, unit tests (95% branch coverage on the whole suite; a pull request into ``develop`` runs only the selected test files, without the floor), solver tests (external Couenne and IPOPT solver binaries), docs, HPR tutorial notebooks, TESPy, build, install smoke
     - Unit tests on Python 3.12 and 3.13, floors, performance, install smoke on Windows and macOS
     - Version-bump check (the **Version bump** job in ``ci.yml``)
   * - PR into ``develop``
     - yes
     - no
     - no
   * - PR into ``main``
     - yes
     - yes
     - yes
   * - Push to ``main`` (release)
     - yes
     - yes
     - no

On a pull request into ``develop`` the unit lane runs only the test files the
change can affect (``scripts/select_tests.py``), from the test map that the
latest release run's unit lane builds and publishes as the ``test-map``
artifact (kept 30 days). Without a map it runs every unit test. The 95% branch
coverage floor applies only when the whole unit suite runs, so a pull request
into ``develop`` that selects a subset leaves it to the pull request into
``main``.

Install smoke tests install the built wheel, not the checkout: every surface,
the core and each optional extra including the aggregate ``full``, in its own
environment in one Ubuntu job, and the core surface on Windows and macOS for
runs headed for ``main``.
Tests use Hypothesis seed ``20260715``. Python comes from ``.python-version``, except the ``unit-py312`` and
``unit-py313`` lanes, which pin their own version.

Cutting a release
-----------------

1. Merge pull requests into ``develop`` as usual. The first merge after a
   release makes ``bump-version.yml`` commit the next patch version
   (for example 0.6.10 → 0.6.11) to ``pyproject.toml``, ``uv.lock`` and
   ``.bumpversion.toml``. Later merges keep that version. Pull before you
   continue working on ``develop``.
2. For a minor or major release instead, bump on ``develop`` yourself; the
   workflow leaves a version that is already ahead of ``main`` alone:

   .. code-block:: bash

      uvx bump-my-version bump minor   # or major

3. In ``docs/release-notes.rst``, move the "Unreleased" section under a
   heading for the new version and its date, condensed to the changes a
   user sees, and start a new, empty "Unreleased" section above it.
4. Open the ``develop`` → ``main`` pull request. Its **Version bump** job
   fails when the version is below ``main``'s or already has a
   ``v<version>`` tag. An equal version passes, so a version merged into
   ``main`` whose release run failed can be released again.
5. Merge once **CI OK (main)** is green. ``release.yml`` then re-validates the
   merged commit, uploads the wheel and sdist to PyPI with trusted publishing,
   and creates the ``v<version>`` tag and GitHub release with the same files
   attached.
6. Zenodo archives the published GitHub release and mints its DOI (the
   GitHub integration, see below). The record's title, creator, licence and
   keywords come from ``CITATION.cff``; update that file, not the Zenodo
   record, when they change.

The bump commit is pushed with the deploy key, so it starts workflow runs
like any push: ``bump-version.yml`` runs again, finds ``develop`` already ahead
of ``main`` and bumps nothing, so it cannot loop. No other workflow runs on a
push to ``develop``. If a ``develop`` → ``main`` pull request is already open
when the bump lands, close and reopen it (or push a commit) so its checks run
on the bumped commit.

A push to ``main`` whose version is already fully released (the published
GitHub release carries both files) runs CI only and publishes nothing.

When a release fails
--------------------

Open the failed **Release** run and choose **Re-run failed jobs** (or re-run
the whole workflow). Every step is safe to repeat: the PyPI upload skips files
that already exist, and a missing, draft or incomplete GitHub release is
created or completed. A version only counts as released once its published
GitHub release carries both files, so a half-finished release is resumed rather
than skipped. Builds are reproducible (``SOURCE_DATE_EPOCH`` is the commit
time), so a full re-run produces the same bytes. A version that reached PyPI can
never be replaced; if its files are wrong, bump the version and release again.

Release planning on ``main`` refuses to publish, and fails the run, when:

- the version is lower than an existing ``vX.Y.Z`` tag (for example, a stale
  pull request merged after a newer release),
- ``v<version>`` already exists on a different commit, or
- the version is on PyPI with no tag or release: an earlier run stopped after
  PyPI, and tagging this commit would pair the earlier commit's PyPI files
  with this commit's GitHub release. Re-run that earlier run's failed jobs
  instead. The pull request's **Version bump** check refuses such a version
  too.

Bump the version above the latest release and merge again.

One-time repository settings
----------------------------

- Ruleset for ``develop`` (id 24361220): changes through a pull request with
  **CI OK** required. Its bypass list holds the admin role and deploy keys
  (``{"actor_type": "DeployKey", "bypass_mode": "always"}``), so the version
  bump can push: GitHub Actions' own token cannot be a bypass actor. The
  repository has a deploy key with write access, an ed25519 key pair made for
  it alone, and its private key is the Actions secret
  ``VERSION_BUMP_DEPLOY_KEY``, which ``bump-version.yml`` checks out and pushes
  with. Without the secret the workflow stops at its first step and says so.
  To replace the key, make a new pair, add the public key as a deploy key with
  write access, set the secret to the private key and delete the old deploy
  key.
- Branch rule for ``main``: require **CI OK (main)**. Remove the old required
  checks (``OpenPinch PR Gate``, ``test``).
- PyPI trusted publisher for ``OpenPinch``: set the workflow file to
  ``release.yml`` and the environment to ``pypi``. The old ``ci-publish.yml``
  publisher and the TestPyPI publisher are no longer used.
- Environment ``pypi``: restrict deployments to the ``main`` branch.
- Zenodo: in Zenodo's GitHub settings (https://zenodo.org/account/settings/github/),
  signed in as an owner of the ``waikato-ahuora-smart-energy-systems``
  organisation (or with its access granted to Zenodo), switch the
  ``OpenPinch`` repository on. From then on each published release gets a
  version DOI, and all versions share one concept DOI for "the latest
  release". Releases published before the switch are not archived.
- A pull request retargeted from ``develop`` to ``main`` has no
  **CI OK (main)** check until its checks re-run, so it cannot merge early:
  push a commit or close and reopen it. Title and description edits do not
  re-run CI.
