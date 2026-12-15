<?php include_once(__DIR__ . '/pages.php'); ?>
<!-- Sticky navigation bar. The Modules menu is built from $FML_PAGES in pages.php, so a new page is added there only. -->
<nav class="navbar navbar-fixed-top" role="navigation">
  <div class="container">
    <div class="navbar-header">
      <button type="button" class="navbar-toggle collapsed" data-toggle="collapse" data-target="#main-nav">
        <span class="icon-bar"></span>
        <span class="icon-bar"></span>
        <span class="icon-bar"></span>
      </button>
      <a class="navbar-brand" href="index.php">FML</a>
    </div>
    <div class="collapse navbar-collapse" id="main-nav">
      <ul class="nav navbar-nav">

        <li class="dropdown">
          <a href="#" class="dropdown-toggle" data-toggle="dropdown">Get started <span class="caret"></span></a>
          <ul class="dropdown-menu">
            <li><a href="start.php#Code">Getting the code: FML 2.0 and 1.0</a></li>
            <li><a href="start.php#Requirements">Requirements</a></li>
            <li><a href="start.php#Compiling">Compiling and build options</a></li>
            <li class="divider"></li>
            <li><a href="start.php#QuickStart">Three quick-start programs</a></li>
            <li><a href="start.php#Example">All code examples</a></li>
            <li class="divider"></li>
            <li><a href="features.php#Ideas">The ideas behind FML</a></li>
            <li><a href="features.php#Features">Everything FML can do</a></li>
          </ul>
        </li>

        <li class="dropdown fml-mega">
          <a href="#" class="dropdown-toggle" data-toggle="dropdown">Modules <span class="caret"></span></a>
          <ul class="dropdown-menu">
<?php foreach ($FML_PAGES as $group) {
  echo "            <li class=\"dropdown-header\">" . $group[1] . "</li>\n";
  foreach ($group[2] as $page)
    echo "            <li><a href=\"" . $page[0] . "\">" . $page[2] . "</a></li>\n";
} ?>
          </ul>
        </li>

        <li class="dropdown">
          <a href="#" class="dropdown-toggle" data-toggle="dropdown">Programs <span class="caret"></span></a>
          <ul class="dropdown-menu">
            <li class="dropdown-header">Codes built on the library</li>
            <li><a href="nbodycode.php">SimulationCode &middot; PM/COLA N-body</a></li>
            <li><a href="cosmology.php">Einstein&ndash;Boltzmann solver &middot; <tt>./cmb</tt></a></li>
            <li><a href="inference.php#Fitting">CosmologyFitting &middot; <tt>./mcmc</tt></a></li>
            <li><a href="amr.php#AMRCode">AMRCode &middot; adaptive-mesh N-body</a></li>
            <li><a href="treepm.php">TreePMCode &middot; TreePM N-body</a></li>
            <li><a href="snapshotanalyzer.php">SnapshotAnalyzer &middot; post-processing</a></li>
          </ul>
        </li>

        <li class="dropdown">
          <a href="#" class="dropdown-toggle" data-toggle="dropdown">Docs <span class="caret"></span></a>
          <ul class="dropdown-menu">
            <li><a href="documentation.php">Documentation: every module</a></li>
            <li><a href="main.pdf">The FML book (PDF)</a></li>
            <li><a href="doxygen/index.html">Doxygen: classes and functions</a></li>
            <li class="divider"></li>
            <li><a href="https://github.com/HAWinther/FML/blob/master/FML/CHANGELOG.md">Changelog &#8599;</a></li>
            <li><a href="https://github.com/HAWinther/FML/blob/master/FML/REFERENCES.md">References &#8599;</a></li>
          </ul>
        </li>

      </ul>
      <ul class="nav navbar-nav navbar-right">
        <li><a href="feedback.php?page=<?php echo rawurlencode(substr($_SERVER['REQUEST_URI'] ?? '', 0, 500)); ?>" title="Ask a question or share feedback">Feedback</a></li>
        <li><a class="nav-github" href="https://github.com/HAWinther/FML"><img src="images/github.png" alt="" width="16" height="16">GitHub</a></li>
      </ul>
    </div>
  </div>
</nav>
<style>
.nav-github img{width:16px;height:16px;filter:invert(1);opacity:.75;margin:-2px 7px 0 0;vertical-align:middle;}
.nav-github:hover img{opacity:1;}
/* Modules: one wide menu with the groups in columns on desktop, a plain list in the phone menu */
.fml-mega .dropdown-header{font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:#2563eb;font-weight:600;padding:10px 20px 4px;}
@media (min-width:768px){
  .fml-mega .dropdown-menu{column-count:3;column-gap:0;width:700px;padding:6px 0 10px;}
  .fml-mega .dropdown-menu > li{break-inside:avoid;}
  .fml-mega .dropdown-menu > li > a{padding:4px 20px;}
}
@media (min-width:992px){.fml-mega .dropdown-menu{column-count:4;width:900px;}}
</style>

<?php if (!empty($front_page_hero)) { ?>
<!-- Front page: big hero instead of the small banner -->
<?php include('hero_block.php'); ?>
<?php } else { ?>
<!-- Page banner -->
<div class="my-header-block">
  <div>
    <h1>FML</h1>
    <h3>A C++ library for large-scale-structure cosmology: parallel grids, particles and solvers, and everything built on them</h3>
  </div>
</div>
<?php } ?>
