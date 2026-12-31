<hr/>
<header class="entry-header text-center">
  <h1 class="entry-title">Table of contents</h1>
</header>
<hr/>

<p>
<a href="index.php">Back to the main page</a>
</p>

<p>
Each page below explains the theory behind the methods and shows how to use them. Every module folder also has a README with the full conventions and the validation, an <tt>example</tt> folder and (for most) a <tt>tests</tt> folder; <tt>FML/CAPABILITIES.md</tt> lists them all and <tt>FML/BUILDING.md</tt> explains the build options. The <a href="main.pdf" style="display: inline">FML book</a> (PDF) covers all of this in one document: the equations, algorithms, usage, validation and references. Detailed tests of the N-body code (PM force and time stepping, high-redshift starts, the PM settings study, halos and PGD, the velocity kick and learned force filter, and the convergence of the halo mass function) are in its <a href="nbodycode.php#Reports" style="display: inline">validation reports</a>. For every class and method see the <a href="doxygen/index.html" style="display: inline">doxygen documentation</a>. As always: test things before using them for something new.
</p>

<?php
include_once(__DIR__ . '/pages.php');
foreach ($FML_PAGES as $g => $group) {
  echo "<p class=\"page-toc\">\n";
  echo "  <span class=\"toc-group\">" . ($g + 1) . ". " . $group[0] . "</span><br>\n";
  foreach ($group[2] as $k => $page)
    echo "  <a href=\"" . $page[0] . "\" class=\"toc-sub\">" . ($g + 1) . "." . ($k + 1) . " " . $page[1] . "</a><br>\n";
  echo "</p>\n\n";
}
?>
<p>Scientific papers, external-code lineage and comparison targets are collected in the <a href="https://github.com/HAWinther/FML/blob/master/FML/REFERENCES.md" style="display: inline">FML reference index</a>. Each module documents its own implementation and validation scope.</p>
