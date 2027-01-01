// Run with Node 22.13+ using node --test tests/course_periods.test.cjs
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { DatabaseSync } = require("node:sqlite");
const test = require("node:test");
const vm = require("node:vm");

function loadApp() {
  const context = vm.createContext({
    window: {}, document: { addEventListener: (_, init) => init() },
    Alpine: { data: (_, factory) => { context.app = factory(); } },
  });
  for (const file of ["schema.js", "db.js", "app.js"]) {
    const code = readFileSync(join(__dirname, "../frontend/js", file), "utf8");
    vm.runInContext(code, context, { filename: file });
  }
  return context;
}

test("periods are normalized, distinct and sorted by start and end", () => {
  const { _coursePeriods: periods } = loadApp();
  assert.equal(periods(null), "");
  assert.equal(periods("导论\n第9-5节\n复习课"), "");
  assert.equal(periods("第11-13节\n第 4 至 5 节\n第4–5节\n第4节\n第6～7节"),
    "第4节、第4-5节、第6-7节、第11-13节");
});

test("identical course names retain separate periods, counts and IDs", t => {
  const context = loadApp();
  const db = new DatabaseSync(":memory:");
  t.after(() => db.close());
  db.exec(context.window.ICS.schema.SCHEMA_SQL);
  db.exec(`
    INSERT INTO courses VALUES ('101','测试课','甲'),('102','测试课','甲'),('103','测试课','乙');
    INSERT INTO lectures(sub_id,course_id,sub_title,summary) VALUES
      ('a','101','2026-09-10第6-7节','摘要'),
      ('b','101','2026-09-08第4-5节','摘要'),
      ('c','101','2026-09-15第4-5节',NULL),
      ('d','102','2026-09-08第11-13节','摘要');
  `);
  // Execute the production query against SQLite in place of sql.js.
  context.ICS = context.window.ICS;
  context._queryAll = sql => db.prepare(sql).all();
  const app = context.app;
  app._refreshCourses();
  const first = app.courses.find(c => c.course_id === "101");
  assert.equal(first.total_count, 3);
  assert.equal(first.summary_count, 2);
  assert.equal(app.courseInfo(first), "课程 ID 101 · 第4-5节、第6-7节");
  assert.equal(app.courseInfo({ course_id: "102" }), "课程 ID 102 · 第11-13节");
  assert.equal(app.courseInfo({ course_id: "103" }), "课程 ID 103");
  assert.equal(app.courseInfo({ course_id: "104" }), "课程 ID 104");
  assert.equal(app.courseInfo(null), "");
});
