Interactive BlueAPI Session
===========================

The ``BlueAPISession`` class provides a rich, interactive IPython environment on top of the standard ``BlueapiClient``. It comes pre-configured with automatic data collection callbacks, live plotting, and convenient shortcuts for dispatching plans.

Launching the Session
---------------------

You can launch an interactive session either through the command-line interface or programmatically in Python.

CLI
^^^

Use the ``sm-bluesky client`` command to start a session. You can specify a remote beamline configuration or provide a local YAML config file.

.. code-block:: bash

    # Connect to a remote beamline server (e.g., p99) with a specific session ID
    sm-bluesky client -b p99 -s my_session

    # Connect using a local configuration file
    sm-bluesky client -c ./src/yaml_config/blueapi_config.yaml -s my_session

.. tip::

    If you omit the ``-s`` flag, the client will automatically restore your last used session (if cached). Otherwise, set ``bc.instrument_session = '<session_id>'`` in the shell before dispatching plans, or use ``-d`` to start a dummy session.

Programmatically
^^^^^^^^^^^^^^^^

You can also embed the session directly into your own Python scripts or Jupyter Notebooks:

.. code-block:: python

    from sm_bluesky.common.clients.blueapi_session import BlueAPISession
    from sm_bluesky.common.cli import load_config

    # Load configuration for a specific beamline
    config = load_config(beamline="p99")
    
    # Initialise the session
    session = BlueAPISession(config=config, instrument_session="my_session")
    
    # Start the interactive IPython shell
    session.start_shell()

To work from a Jupyter notebook instead of a terminal, see `Using the Session in a Jupyter Notebook`_.

The Interactive Shell Environment
---------------------------------

Once the interactive IPython shell is running, you have access to:

* ``bc``: The underlying ``BlueapiClient`` instance.
* ``pl``: A shortcut to access available plans (e.g., ``pl.step_scan(...)``).
* ``dev``: A shortcut to access available devices (e.g., ``dev.dcm``).
* ``show_plan()``: Prints a list of all plans available on the server.
* ``show_devices()``: Prints a list of all devices available on the server.
* ``scans``: A dictionary of ``ScanRecord`` with key ``scan_id``, each holding ``data`` (measurements), ``analysis`` (fit summaries keyed by Y channel), and ``meta`` (stores the run's ``start``, ``descriptors``, and ``stop`` documents, with ``scan_axes`` and ``detector_fields`` properties).
* ``plot(scan_id=None, cmap="viridis")``: Opens a live plot: an interactive Matplotlib window in a terminal (see `Interactive Plotting`_), or a Plotly figure in the cell output in a Jupyter notebook (see `Using the Session in a Jupyter Notebook`_).
* ``close_plots()``: Stops all live plots refreshing (and closes Matplotlib windows).
* ``run(script)``: Executes a Python script inside the active session namespace (a shortcut for ``%run -i <script>``).
* ``fit_scan(scan_id=None, x=None, y=None, guess=None, log_df=None)``: Performs a 1D Gaussian fit, centre-of-mass (COM) calculation, and derivative on one channel of a scan, and stores the result in ``scans[scan_id].analysis``.
* ``set_fit_axes(x=None, y=None, log_df=False)``: Sets preferred X and Y channel names (and optional log derivative flag) for ``fit_scan()`` for post-scan analysis.
* ``last_fit``: Stores the latest fitted summary parameters (``x``, ``y``, ``centre``, ``com``, ``max_slope_x``, ``min_slope_x``, ``zero_crossing``) for interactive use and scripting.

Writing & Running Scan Scripts
------------------------------

To automate sequences of scans, loops, or custom logic, you can write a standard Python script that directly uses session objects (``pl``, ``dev``, ``bc``, ``scans``, ``plot``) and run it inside the session.

Creating a Script
^^^^^^^^^^^^^^^^^

Create a ``.py`` file (for example, ``my_scans.py``) containing the plans and Python logic you want to execute:

.. code-block:: python

    # my_scans.py
    from time import sleep

    for num_points in range(2, 5):
        print(f"Running count scan with {num_points} points...")
        pl.count([dev.pgm.energy], num_points, 0.5)
        sleep(1.0)

    # Stack a step scan afterwards
    pl.step_scan([dev.idd_gap], [[dev.pgm.energy, [200, 300, 10]]])

    # Access the auto-fitted parameters from the last scan
    print(f"Peak centre: {last_fit.centre}, COM: {last_fit.com}, Zero crossings: {last_fit.zero_crossing}")
    print(f"Slopes: max={last_fit.max_slope_x}, min={last_fit.min_slope_x}")

Running the Script
^^^^^^^^^^^^^^^^^^

From inside the interactive ``BlueAPISession`` shell, pass the script path to ``run()``:

.. code-block:: python

    run("my_scans.py")

    # Or using IPython's built-in magic with the -i flag:
    %run -i my_scans.py

.. note::

    ``run("my_scans.py")`` validates the script's Python syntax and ``Ctrl+C`` interruption continue to work automatically during each scan.

Data Collection & Live Plotting
-------------------------------

When you initialise a ``BlueAPISession``, it automatically subscribes to data events from the BlueAPI server. As you run plans, data points are collected and stored in memory.

Accessing Data
^^^^^^^^^^^^^^

Live data is stored in the ``scans`` dictionary, keyed by ``scan_id``. Each entry is a ``ScanRecord`` with ``.data``, ``.analysis``, and ``.meta``.

.. code-block:: python

    # Run a simple count on the DCM device
    pl.count(dev.dcm)

    # Run a step scan
    # - Detectors: [dev.idd_gap]
    # - Axes & Ranges: [[dev.pgm.energy, [start=200, stop=300, step=1]]]
    pl.step_scan([dev.idd_gap], [[dev.pgm.energy, [200, 300, 1]]])

    # Access the collected data for a specific scan ID
    print(scans["1"].data)

    # Or access data from the most recent scan
    last_scan_id = next(reversed(scans))
    print(scans[last_scan_id].data)

Scan Fitting & Auto-Analysis
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default (``auto_analyse=True``), ``BlueAPISession`` automatically analyses each scan when it completes:

* Picks the X axis from the scanned motor (falling back to ``Point number`` when no motor is hinted) and the Y channels from the detector fields of the run's documents.
* Fits a 1D Gaussian plus linear background to every Y channel against X.
* Calculates the centre of mass (COM) and 1st/2nd numerical derivatives (``d1``, ``d2``).
* Stores one ``FitSummary`` per Y channel in ``scans[scan_id].analysis[y]``, holding the fitted ``x`` and ``y`` names, ``log_df``, the curves (``gaussian``, ``d1``, ``d2``), and the parameters (``centre``, ``fwhm``, ``height``, ``amplitude``, ``sigma``, ``com``, ``zero_crossing``, ``max_slope_x``, ``min_slope_x``).
* Updates ``last_fit`` from the first Y channel whose Gaussian fit succeeds (or the first channel if none do).

You can also configure preferred fit axes or run fits manually on any scan:

.. code-block:: python

    # Set preferred X and Y channels for auto-analysis and fit_scan()
    set_fit_axes(x="pgm-energy", y="det1")

    # Fit the most recent scan (or pass a specific scan_id, x, y, or initial guess)
    res = fit_scan()
    res = fit_scan(scan_id="30", x="pgm-energy", y="det1")

    # Look up the fit of a specific channel
    fit = scans["30"].analysis["det1"]
    print(fit.x, fit.y, fit.centre, fit.fwhm, fit.height)

    # Access the latest fitted summary parameters via last_fit
    print(
        last_fit.centre,
        last_fit.com,
        last_fit.max_slope_x,
        last_fit.min_slope_x,
        last_fit.zero_crossing,
    )

Interactive Plotting
^^^^^^^^^^^^^^^^^^^^

You can visualise this data in near real-time using the built-in interactive plot window. By default, the window will attempt to open automatically, but you can also summon it manually:

.. code-block:: python

    # Open the plotting window for the current data
    plot()

    # Open the plotting window for a specific scan with a custom 2D colormap
    plot(scan_id="123", cmap="plasma")

The interactive plot window polls for new data in the background as a scan progresses and provides controls in the side panel for:

* **Scan Selection:** Toggle recent scans or add a specific scan by ID.
* **Channel Selection:** Choose the X axis and toggle multiple Y channels (in **1D Line** mode), or choose X, Y, and colour Z channels (in **2D** modes). In 2D modes X defaults to the fast scanned axis, Y to the next slower one and Z to a fitted or detector channel; a channel you pick stays selected across new scans while it exists.
* **Plot Mode:**
    * **1D Line:** Plot one or more Y channels against a selected X axis (or ``Point number``) across all active scans.
    * **2D Grid:** Rebin 2D step or fast grid scans into a 2D heatmap (``X``, ``Y``, and colour ``Z``) with a colorbar, automatically falling back to a scatter plot for ungridded points.
    * **2D Contour:** Render filled triangulated contours of ``(X, Y, Z)`` data with a colorbar (falling back to a scatter plot when points are collinear or fewer than three).
* **Log Scale:** Toggle logarithmic scaling on the Y axis (in **1D Line** mode) or on the colour normalisation (in **2D Grid** and **2D Contour** modes).
* **Fit Curves:** In **1D Line** mode, overlay the ``Gaussian fit``, ``d/dx`` or ``d²/dx²`` (labelled ``d ln(y)/dx`` and ``d² ln(y)/dx²`` when fitted with ``log_df=True``) of each selected Y channel that was fitted. Turning one on switches X to the axis the fit used; fits are hidden if a different X is selected. Derivatives use a second Y axis on the right, and the legend lists the fitted parameters.

.. note::

    ``plot()`` picks its plotting backend automatically: the Matplotlib window described above in a terminal, and an in-browser Plotly figure inside a Jupyter kernel (see `Using the Session in a Jupyter Notebook`_). Override it per call with ``plot(backend="matplotlib")`` or ``plot(backend="plotly")``, or for the whole session with ``session.plot_backend = "plotly"``. The Plotly backend only works in a Jupyter notebook: in a terminal or plain script ``plot(backend="plotly")`` prints an error and draws nothing. In a notebook, ``backend="matplotlib"`` draws with whichever Matplotlib backend the notebook uses (a static image with the default inline backend).

Using the Session in a Jupyter Notebook
---------------------------------------

``BlueAPISession`` also works from a Jupyter notebook, including notebooks whose kernel runs remotely through Jupyter Enterprise Gateway (JEG). A desktop plot window cannot open there, so ``plot()`` instead draws an interactive Plotly figure in the cell output, which your browser renders and which updates live while plans run.

Creating the Session
^^^^^^^^^^^^^^^^^^^^

Create the session in a notebook cell. Do not call ``start_shell()``; use the session's attributes directly instead:

.. code-block:: python

    from sm_bluesky.common.clients.blueapi_session import BlueAPISession
    from sm_bluesky.common.cli import load_config

    config = load_config(beamline="p99")
    session = BlueAPISession(config=config, instrument_session="my_session")

    # The shortcuts that the shell provides are attributes of the session
    bc = session.bc
    pl = bc.plans
    dev = bc.devices
    scans = session.scans

If the BlueAPI server needs authentication and you have no cached token, the login link is printed in the cell output; open it in your browser to finish logging in.

Live Plotting in the Notebook
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Call ``session.plot()`` in its own cell, then run plans in later cells. The figure stays where it was first displayed and refreshes about once a second while each plan runs (only when new data, scans or fits have arrived):

.. code-block:: python

    # Follow the latest scan: switches to each new scan as it starts
    session.plot()

    pl.step_scan([dev.idd_gap], [[dev.pgm.energy, [200, 300, 1]]])

Instead of the Matplotlib side panel, the notebook plot is controlled in two ways:

* **Legend clicks:** Click a legend entry to hide or show that trace, or double-click it to show only that trace. Traces are grouped by scan under a heading with the scan number and plan name (for example ``Scan 12 (step_scan)``). Zoom, pan and legend choices are kept while the plot updates, and reset when the plot switches to a different scan.
* **Keyword arguments:** Choose what is plotted when calling ``plot()``. Call it again to change the choice.

.. code-block:: python

    # Compare two scans, with two Y channels against a chosen X
    session.plot(scans=["10", "12"], x="pgm-energy", y=["det1", "fluo"])

    # Show the Gaussian fit and first derivative straight away
    session.plot(fits=["gaussian", "d1"])

    # Log Y axis
    session.plot(log=True)

    # 2D heatmap or contour of the latest scan, with a custom colour scale
    session.plot(mode="2d", x="x_motor", y="y_motor", z="det1", cmap="plasma")
    session.plot(mode="contour", log=True)

The keyword arguments are:

* ``scans``: one scan ID or a list of them. By default only the latest scan is shown and the plot follows new scans as they start. ``plot("12")`` is the same as ``plot(scans=["12"])``.
* ``x``, ``y``: the X channel and one or more Y channels for **1D** plots. By default Y is a fitted or detector channel, and X is the axis the fit used, otherwise the fastest scanned axis, otherwise ``Point number``. If a scan lacks the chosen X, ``Point number`` is used and the title says so.
* ``z``: the colour channel for **2D** plots (``x`` and a single ``y`` then choose the two axes). By default X is the fast scanned axis and Y the next slower one, from the scan's ``hints.dimensions`` (falling back to the first data fields), and Z is a fitted or detector channel.
* ``mode``: ``"1d"`` (default), ``"2d"`` (alias ``"grid"``; a rebinned heatmap) or ``"contour"`` (filled contours). 2D plots show the most recent of the selected scans and fall back to a scatter plot when the points do not form a grid or cannot be contoured.
* ``log``: logarithmic Y axis in 1D, or logarithmic colour scale (``log10`` of positive values) in 2D.
* ``fits``: fit curves shown at first: ``True`` for all, or any of ``"gaussian"``, ``"d1"``, ``"d2"``. Fits that are not listed are still added to the legend, hidden, so one click shows them. Fits are only drawn against the X they were fitted on; derivatives use a second Y axis on the right (its scale is shown when a derivative is requested with ``fits``), and the legend title lists the fitted parameters.
* ``cmap``: a Plotly colour scale name for 2D plots (for example ``"viridis"``, ``"plasma"`` or ``"viridis_r"``).

Each ``plot()`` call starts a new live figure and stops the earlier notebook figures refreshing (they stay in the notebook as they were), so re-running a cell does not pile up live plots. Pass ``keep_previous=True`` to keep several figures live at once, for example a 1D and a 2D view of the same scan. ``session.close_plots()`` stops all of them.

.. note::

    The figure is displayed with the ``application/vnd.plotly.v1+json`` output type, which JupyterLab 4+ and Jupyter Notebook 7+ render through the ``jupyterlab-plotly`` extension. The extension is installed together with the ``plotly`` Python package, so under JEG ``plotly`` must be installed both in the kernel image (it comes with ``sm-bluesky[client]``) and in the environment that runs the JupyterLab server, at roughly matching versions (the same major version). Without the extension the cell shows only ``<Plotly figure: ...>``.


Session Caching & Variable Persistence
--------------------------------------

The interactive client automatically caches your active session ID and collected scan data so you can seamlessly resume your work after closing the terminal.

Automatic Caching
^^^^^^^^^^^^^^^^^

- **Session ID:** When you launch the client with the ``-s`` flag (e.g., ``sm-bluesky client -b i10 -s my_session``), your session ID is remembered. The next time you launch the client without the ``-s`` flag, it will automatically reconnect to ``my_session``.
- **Scan Data:** Every time a hardware scan completes, the collected record (data, analysis, and metadata) is automatically saved to a local cache (``~/.sm-bluesky/cache/``). When you restart your client and reconnect to the same session, your previous ``scans`` are automatically loaded back into memory, allowing you to instantly run ``plot()`` on older scans. Fits you run manually with ``fit_scan()`` are not cached; re-run them after a restart if needed.

User Variables
^^^^^^^^^^^^^^

There is no easy way to restore the whole namespace as we have active network connections and thread locking is used by the client. Therefore while ``scans`` are cached automatically, any custom variables or processed data arrays you create must be manually set to be persistent. 

You can save these across sessions using IPython's built-in ``%store`` magic command:

.. tip::

    **Saving a variable:**
    
    .. code-block:: python
    
        # Create a variable
        my_custom_data = [v * 2.5 for v in scans["123"].data["det1"]]
        
        # Store it to the local IPython cache
        %store my_custom_data

    **Restoring a variable (after restarting the client):**
    
    .. code-block:: python

        # Retrieve the variable from the local IPython cache
        %store -r my_custom_data
        
        print(my_custom_data)

    To view all currently stored variables, simply run ``%store`` without any arguments. You can also restore previously saved variables into your current namespace with ``%store -r``.
